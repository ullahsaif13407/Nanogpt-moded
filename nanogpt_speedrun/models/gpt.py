"""GPT model implementation with MTP, value embeddings, skip connections, and smear."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, List

from .components import TransformerBlock


@dataclass
class GPTConfig:
    """GPT model configuration.

    Attributes:
        n_layer: Number of transformer layers
        n_head: Number of attention heads
        n_embd: Embedding dimension
        vocab_size: Vocabulary size
        block_size: Maximum sequence length
        bias: Whether to use bias in linear layers
        dropout: Dropout probability
        use_rope: Whether to use rotary positional embeddings
        use_qk_norm: Whether to use QK normalization (always True in this implementation)
        activation: Activation function (always 'relu_squared' in this implementation)
        expansion_factor: MLP expansion factor
        num_mtp_heads: Number of multi-token prediction heads (predict t+1 .. t+num_mtp_heads)
        num_value_embeds: Number of value embedding sets
        use_skip_connections: Whether to use skip connections (block 3 -> block 6, x0 lambdas)
        use_smear: Whether to use the 1-token lookback smear module
        softcap: Softcap value for logit capping before cross-entropy
        softcap_offset: Offset added to logits before softcap sigmoid
        softcap_temp: Temperature for softcap sigmoid
    """
    n_layer: int = 11
    n_head: int = 12
    n_embd: int = 768
    vocab_size: int = 50257
    block_size: int = 1024
    bias: bool = False
    dropout: float = 0.0
    use_rope: bool = True
    use_qk_norm: bool = True
    activation: str = 'relu_squared'
    expansion_factor: int = 4
    num_mtp_heads: int = 3
    num_value_embeds: int = 5
    use_skip_connections: bool = True
    use_smear: bool = True
    softcap: float = 23.0
    softcap_offset: float = 5.0
    softcap_temp: float = 7.5

    @classmethod
    def from_dict(cls, config_dict: dict) -> 'GPTConfig':
        """Create config from dictionary.

        Args:
            config_dict: Configuration dictionary

        Returns:
            GPTConfig instance
        """
        # Filter to only valid fields
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in config_dict.items() if k in valid_fields}
        return cls(**filtered)

    def to_dict(self) -> dict:
        """Convert config to dictionary.

        Returns:
            Configuration dictionary
        """
        return {
            'n_layer': self.n_layer,
            'n_head': self.n_head,
            'n_embd': self.n_embd,
            'vocab_size': self.vocab_size,
            'block_size': self.block_size,
            'bias': self.bias,
            'dropout': self.dropout,
            'use_rope': self.use_rope,
            'use_qk_norm': self.use_qk_norm,
            'activation': self.activation,
            'expansion_factor': self.expansion_factor,
            'num_mtp_heads': self.num_mtp_heads,
            'num_value_embeds': self.num_value_embeds,
            'use_skip_connections': self.use_skip_connections,
            'use_smear': self.use_smear,
            'softcap': self.softcap,
            'softcap_offset': self.softcap_offset,
            'softcap_temp': self.softcap_temp,
        }


# Mapping from layer index to value_embed index.
# Layers 1, 2 get value_embeds 0, 1; layers 8, 9, 10 get 2, 3, 4.
VALUE_EMBED_LAYER_MAP = {
    1: 0,
    2: 1,
    8: 2,
    9: 3,
    10: 4,
}


class GPT(nn.Module):
    """GPT Language Model with MTP, value embeddings, skip connections, and smear.

    Args:
        config: Model configuration
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # Token embeddings
        self.transformer = nn.ModuleDict({
            'wte': nn.Embedding(config.vocab_size, config.n_embd),
            'drop': nn.Dropout(config.dropout),
            'h': nn.ModuleList([
                TransformerBlock(
                    n_embd=config.n_embd,
                    n_head=config.n_head,
                    expansion_factor=config.expansion_factor,
                    bias=config.bias,
                    dropout=config.dropout,
                    use_rope=config.use_rope,
                    max_seq_len=config.block_size,
                )
                for _ in range(config.n_layer)
            ]),
            'ln_f': nn.LayerNorm(config.n_embd, bias=config.bias),
        })

        # Language model head (primary, for next-token prediction)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: share weights between token embeddings and lm_head
        self.transformer.wte.weight = self.lm_head.weight

        # --- Multi-Token Prediction (MTP) heads ---
        # Extra projection heads for t+2, t+3, etc. (head 0 is the primary lm_head)
        self.mtp_projections = nn.ModuleList()
        for i in range(config.num_mtp_heads - 1):
            # Small projection: n_embd -> n_embd, then reuse lm_head for vocab projection
            self.mtp_projections.append(nn.Linear(config.n_embd, config.n_embd, bias=False))

        # --- Value Embeddings ---
        # 5 sets of learned token embeddings mixed into attention V
        if config.num_value_embeds > 0:
            self.value_embeds = nn.Parameter(
                0.01 * torch.randn(config.num_value_embeds * config.vocab_size, config.n_embd)
            )
            # Gate for mixing value embeddings: uses first 6 dims of concatenated x and ve
            # Input is 12 dims (6 from x + 6 from ve), output is 1 dim
            self.ve_gate_linear = nn.Linear(12, 1, bias=False)
            nn.init.zeros_(self.ve_gate_linear.weight)
        else:
            self.value_embeds = None
            self.ve_gate_linear = None

        # --- Residual Stream Scalars ---
        # Per-layer parameters for modulating residual connections
        # resid_lambdas: n_layer values, init ~1.1
        # sa_lambdas: n_layer*2 values for attention Q/KV scaling and output scaling
        # bigram_lambdas: n_layer values, init ~0.1
        n = config.n_layer
        resid_init = torch.full((n,), 1.1)
        sa_init = torch.ones(n * 2)  # pairs of (qkv_scale, out_scale) per layer
        bigram_init = torch.full((n,), 0.1)
        self.scalars = nn.ParameterDict({
            'resid_lambdas': nn.Parameter(resid_init),
            'sa_lambdas': nn.Parameter(sa_init),
            'bigram_lambdas': nn.Parameter(bigram_init),
        })

        # --- Skip Connections ---
        if config.use_skip_connections:
            # Learnable per-layer scaling of initial embedding x0
            self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
            # Skip connection from block 3 -> block 6 with a learned gate
            self.skip_gate = nn.Linear(12, 1, bias=False)
            nn.init.zeros_(self.skip_gate.weight)
            # skip_lambda: scalar parameter for gating the skip connection magnitude
            self.skip_lambda = nn.Parameter(torch.tensor(0.0))
        else:
            self.x0_lambdas = None
            self.skip_gate = None
            self.skip_lambda = None

        # --- Smear Module (1-token lookback) ---
        if config.use_smear:
            self.smear_gate = nn.Linear(12, 1, bias=False)
            nn.init.zeros_(self.smear_gate.weight)
            self.smear_lambda = nn.Parameter(torch.tensor(0.0))
        else:
            self.smear_gate = None
            self.smear_lambda = None

        # Initialize weights
        self.apply(self._init_weights)

        # Apply special scaled init to residual projections
        for name, param in self.named_parameters():
            if name.endswith('c_proj.weight'):
                # Scale by 1/sqrt(2*n_layer) for residual projections
                torch.nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

        # Re-apply zero initialization for gate modules (overwritten by self.apply above)
        if self.ve_gate_linear is not None:
            nn.init.zeros_(self.ve_gate_linear.weight)
        if self.skip_gate is not None:
            nn.init.zeros_(self.skip_gate.weight)
        if self.smear_gate is not None:
            nn.init.zeros_(self.smear_gate.weight)

        # Restore correct scalar initializations (overwritten by self.apply above)
        with torch.no_grad():
            self.scalars['resid_lambdas'].fill_(1.1)
            self.scalars['sa_lambdas'].fill_(1.0)
            self.scalars['bigram_lambdas'].fill_(0.1)
            if self.x0_lambdas is not None:
                self.x0_lambdas.fill_(0.0)
            if self.skip_lambda is not None:
                self.skip_lambda.fill_(0.0)
            if self.smear_lambda is not None:
                self.smear_lambda.fill_(0.0)

        print(f"Initialized GPT model with {self.get_num_params():,} parameters")

    def _init_weights(self, module):
        """Initialize weights.

        Args:
            module: Module to initialize
        """
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
            if module.weight is not None:
                torch.nn.init.ones_(module.weight)

    def get_num_params(self, non_embedding: bool = True) -> int:
        """Get number of parameters.

        Args:
            non_embedding: If True, exclude embedding parameters

        Returns:
            Number of parameters
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wte.weight.numel()
        return n_params

    def _compute_ve_gate(self, x: torch.Tensor, ve: torch.Tensor) -> torch.Tensor:
        """Compute value embedding gate from first 6 dims of x and ve.

        Gate = 2 * sigmoid(linear(cat(x[:6], ve[:6])))

        Args:
            x: Hidden states (batch, seq_len, n_embd)
            ve: Value embedding (batch, seq_len, n_embd)

        Returns:
            Gate value (batch, seq_len, 1)
        """
        # Take first 6 dims from each
        x_slice = x[:, :, :6]   # (B, T, 6)
        ve_slice = ve[:, :, :6]  # (B, T, 6)
        combined = torch.cat([x_slice, ve_slice], dim=-1)  # (B, T, 12)
        gate = 2.0 * torch.sigmoid(self.ve_gate_linear(combined))  # (B, T, 1)
        return gate

    def _get_value_embed_for_layer(
        self, layer_idx: int, idx: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """Get the value embedding for a specific layer, looked up by token indices.

        Args:
            layer_idx: Layer index
            idx: Token indices (batch, seq_len)

        Returns:
            Value embedding (batch, seq_len, n_embd) or None if this layer has no ve
        """
        if self.value_embeds is None:
            return None
        if layer_idx not in VALUE_EMBED_LAYER_MAP:
            return None
        ve_idx = VALUE_EMBED_LAYER_MAP[layer_idx]
        # value_embeds is (num_ve * vocab_size, n_embd)
        # Offset into the correct set
        offset = ve_idx * self.config.vocab_size
        # Gather embeddings for the input tokens
        lookup_idx = idx + offset  # (B, T)
        ve = self.value_embeds[lookup_idx]  # (B, T, n_embd)
        return ve

    def _softcap_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply softcap to logits before cross-entropy.

        logits = cap * sigmoid((logits + offset) / temp)

        Args:
            logits: Raw logits (*, vocab_size)

        Returns:
            Softcapped logits
        """
        cap = self.config.softcap
        offset = self.config.softcap_offset
        temp = self.config.softcap_temp
        return cap * torch.sigmoid((logits + offset) / temp)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        schedule_config: Optional[Dict] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass.

        Args:
            idx: Input token indices (batch, seq_len)
            targets: Target token indices (batch, seq_len) for computing loss
            attention_mask: Optional attention mask (batch, seq_len, seq_len)
            schedule_config: Optional dict with training schedule parameters:
                - mtp_weights: List[float] weights for each MTP head (e.g. [1.0, 0.5, 0.25])
                - train_max_seq_len: int, max sequence length for this training stage

        Returns:
            tuple: (logits, loss)
                - logits: Output logits (batch, seq_len, vocab_size) from primary head
                - loss: Combined cross-entropy loss if targets provided, else None
        """
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, (
            f"Sequence length {t} exceeds block_size {self.config.block_size}"
        )

        # Parse schedule config
        if schedule_config is None:
            schedule_config = {}
        mtp_weights = schedule_config.get('mtp_weights', [1.0])
        num_active_heads = len(mtp_weights)

        # Token embeddings
        x = self.transformer.wte(idx)  # (b, t, n_embd)
        x = self.transformer.drop(x)

        # Normalize initial embedding for x0 skip connections
        x0 = F.layer_norm(x, [self.config.n_embd]) if self.config.use_skip_connections else None

        # --- Smear Module: 1-token lookback ---
        if self.config.use_smear and self.smear_gate is not None and t > 1:
            # Gate based on first 12 dims of x (broadcast across batch and seq)
            # x[:, :, :12] -> (B, T, 12), but gate is based on position-agnostic features
            smear_input = x[:, :, :12]  # (B, T, 12)
            smear_g = torch.sigmoid(self.smear_gate(smear_input))  # (B, T, 1)
            # x[1:] = x[1:] + smear_lambda * sigmoid(smear_gate(x[:12])) * x[:-1]
            x_shifted = x[:, :-1, :].clone()  # (B, T-1, C)
            x = x.clone()
            x[:, 1:, :] = x[:, 1:, :] + self.smear_lambda * smear_g[:, 1:, :] * x_shifted

        # Save block 3 output for skip connection to block 6
        saved_block3_output = None

        # Transformer blocks
        for layer_idx, block in enumerate(self.transformer.h):
            # Get residual stream scalars for this layer
            resid_lambda = self.scalars['resid_lambdas'][layer_idx]
            sa_lambda_qkv = self.scalars['sa_lambdas'][layer_idx * 2]
            sa_lambda_out = self.scalars['sa_lambdas'][layer_idx * 2 + 1]
            bigram_lambda = self.scalars['bigram_lambdas'][layer_idx]

            # x0 skip connection lambda
            x0_lambda = 0.0
            if self.x0_lambdas is not None:
                x0_lambda = self.x0_lambdas[layer_idx]

            # Value embedding for this layer
            ve = self._get_value_embed_for_layer(layer_idx, idx)
            ve_gate = None
            if ve is not None:
                ve_gate = self._compute_ve_gate(x, ve)

            x = block(
                x,
                attention_mask=attention_mask,
                value_embed=ve,
                ve_gate=ve_gate,
                resid_lambda=resid_lambda,
                x0=x0,
                x0_lambda=x0_lambda,
                sa_lambda_qkv=sa_lambda_qkv,
                sa_lambda_out=sa_lambda_out,
                bigram_lambda=bigram_lambda,
            )

            # Save block 3 output (0-indexed, so layer_idx == 3)
            if layer_idx == 3 and self.config.use_skip_connections:
                saved_block3_output = x.clone()

            # Apply skip connection at block 6 (0-indexed, layer_idx == 6)
            if (
                layer_idx == 6
                and self.config.use_skip_connections
                and saved_block3_output is not None
                and self.skip_gate is not None
                and x0 is not None
            ):
                # x = x + sigmoid(skip_lambda) * 2 * sigmoid(skip_gate(x0[:12])) * saved_block3_output
                skip_input = x0[:, :, :12]  # (B, T, 12)
                skip_g = 2.0 * torch.sigmoid(self.skip_gate(skip_input))  # (B, T, 1)
                skip_scale = torch.sigmoid(self.skip_lambda)
                x = x + skip_scale * skip_g * saved_block3_output

        # Final layer norm
        x = self.transformer.ln_f(x)

        # --- Primary head (t+1 prediction) ---
        logits = self.lm_head(x)  # (b, t, vocab_size)

        # Compute loss if targets provided
        loss = None
        if targets is not None:
            total_loss = torch.tensor(0.0, device=device)
            total_weight = 0.0

            for head_idx in range(num_active_heads):
                if head_idx >= len(mtp_weights) or mtp_weights[head_idx] == 0.0:
                    continue

                weight = mtp_weights[head_idx]

                if head_idx == 0:
                    # Primary head: predict t+1
                    head_logits = logits
                else:
                    # MTP head: predict t+(head_idx+1) using a small projection
                    proj_idx = head_idx - 1
                    if proj_idx < len(self.mtp_projections):
                        projected = self.mtp_projections[proj_idx](x)
                        head_logits = self.lm_head(projected)
                    else:
                        continue

                # Build targets for this head: shifted by head_idx positions
                # For head k (0-indexed), target at position i is token at i+k+1
                # We need to shift targets left by head_idx positions
                if head_idx == 0:
                    head_targets = targets
                else:
                    # targets[:, head_idx:] aligned with logits[:, :-head_idx]
                    head_targets = torch.full_like(targets, -1)
                    if t > head_idx:
                        head_targets[:, :-head_idx] = targets[:, head_idx:]

                # Apply softcap
                capped_logits = self._softcap_logits(head_logits)

                # Cross-entropy loss
                head_loss = F.cross_entropy(
                    capped_logits.view(-1, capped_logits.size(-1)),
                    head_targets.view(-1),
                    ignore_index=-1,
                )

                total_loss = total_loss + weight * head_loss
                total_weight += weight

            # Normalize by total weight
            if total_weight > 0:
                loss = total_loss / total_weight
            else:
                loss = total_loss

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """Generate tokens autoregressively.

        Args:
            idx: Input token indices (batch, seq_len)
            max_new_tokens: Number of tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_k: If specified, only sample from top-k logits

        Returns:
            Generated token indices (batch, seq_len + max_new_tokens)
        """
        for _ in range(max_new_tokens):
            # Crop to block_size if needed
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]

            # Forward pass (no MTP during generation)
            logits, _ = self(idx_cond)

            # Get logits for last position
            logits = logits[:, -1, :] / temperature

            # Optional top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')

            # Sample
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)

            # Append to sequence
            idx = torch.cat([idx, idx_next], dim=1)

        return idx

    @classmethod
    def from_pretrained(cls, model_path: str) -> 'GPT':
        """Load model from checkpoint.

        Args:
            model_path: Path to checkpoint file

        Returns:
            GPT model instance
        """
        checkpoint = torch.load(model_path, map_location='cpu')
        config = GPTConfig.from_dict(checkpoint['config'])
        model = cls(config)
        model.load_state_dict(checkpoint['model'])
        return model


# Pre-defined model configurations
def create_gpt_124M(**kwargs) -> GPT:
    """Create 124M parameter GPT model.

    Returns:
        GPT model with 124M parameters
    """
    config = GPTConfig(
        n_layer=11,
        n_head=12,
        n_embd=768,
        vocab_size=50257,
        block_size=1024,
        **kwargs
    )
    return GPT(config)


def create_gpt_324M(**kwargs) -> GPT:
    """Create 324M parameter GPT model.

    Returns:
        GPT model with 324M parameters
    """
    config = GPTConfig(
        n_layer=16,
        n_head=16,
        n_embd=1024,
        vocab_size=50257,
        block_size=1024,
        **kwargs
    )
    return GPT(config)
