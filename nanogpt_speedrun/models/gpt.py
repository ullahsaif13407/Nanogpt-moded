"""GPT model implementation."""

import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Optional, Tuple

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
        }


class GPT(nn.Module):
    """GPT Language Model.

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

        # Language model head
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: share weights between token embeddings and lm_head
        self.transformer.wte.weight = self.lm_head.weight

        # Initialize weights
        self.apply(self._init_weights)

        # Apply special scaled init to residual projections
        for name, param in self.named_parameters():
            if name.endswith('c_proj.weight'):
                # Scale by 1/sqrt(2*n_layer) for residual projections
                torch.nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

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
            torch.nn.init.zeros_(module.bias)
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

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass.

        Args:
            idx: Input token indices (batch, seq_len)
            targets: Target token indices (batch, seq_len) for computing loss
            attention_mask: Optional attention mask (batch, seq_len, seq_len)

        Returns:
            tuple: (logits, loss)
                - logits: Output logits (batch, seq_len, vocab_size)
                - loss: Cross-entropy loss if targets provided, else None
        """
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"Sequence length {t} exceeds block_size {self.config.block_size}"

        # Token embeddings
        x = self.transformer.wte(idx)  # (b, t, n_embd)
        x = self.transformer.drop(x)

        # Transformer blocks
        for block in self.transformer.h:
            x = block(x, attention_mask)

        # Final layer norm
        x = self.transformer.ln_f(x)

        # Language model head
        logits = self.lm_head(x)  # (b, t, vocab_size)

        # Compute loss if targets provided
        loss = None
        if targets is not None:
            # Flatten for cross-entropy
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,  # Ignore padding tokens
            )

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

            # Forward pass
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


import math
import torch.nn.functional as F
