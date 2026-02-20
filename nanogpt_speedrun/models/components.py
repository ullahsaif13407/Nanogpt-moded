"""Transformer building blocks: Attention, MLP, TransformerBlock."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional

from .rope import RotaryPositionalEmbedding, apply_rope

# Fused kernel availability (lazy import to avoid circular deps)
_fused_linear_relu_sq = None

def _get_fused_linear_relu_sq():
    """Lazily import fused kernel to avoid circular imports."""
    global _fused_linear_relu_sq
    if _fused_linear_relu_sq is None:
        try:
            from ..kernels.fused_ops import fused_linear_relu_sq
            _fused_linear_relu_sq = fused_linear_relu_sq
        except ImportError:
            _fused_linear_relu_sq = False  # sentinel: tried and failed
    return _fused_linear_relu_sq if _fused_linear_relu_sq is not False else None


class ReLUSquared(nn.Module):
    """ReLU squared activation: ReLU(x) squared."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply ReLU squared activation.

        Args:
            x: Input tensor

        Returns:
            ReLU squared(x) = (max(0, x)) squared
        """
        relu_x = F.relu(x)
        return relu_x * relu_x


class QKNormAttention(nn.Module):
    """Multi-head attention with QK normalization and optional RoPE.

    Args:
        n_embd: Embedding dimension
        n_head: Number of attention heads
        bias: Whether to use bias in projections
        dropout: Dropout probability
        use_rope: Whether to use rotary positional embeddings
        max_seq_len: Maximum sequence length for RoPE
        use_flash: Whether to use Flash Attention (if available)
    """

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        bias: bool = False,
        dropout: float = 0.0,
        use_rope: bool = True,
        max_seq_len: int = 2048,
        use_flash: bool = True,
    ):
        super().__init__()
        assert n_embd % n_head == 0, f"n_embd ({n_embd}) must be divisible by n_head ({n_head})"

        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.dropout = dropout
        self.use_rope = use_rope
        self.use_flash = use_flash and hasattr(F, 'scaled_dot_product_attention')

        # QKV projection (combined for efficiency)
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=bias)

        # Output projection
        self.c_proj = nn.Linear(n_embd, n_embd, bias=bias)

        # Dropout
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # QK normalization layers
        self.q_norm = nn.LayerNorm(self.head_dim, elementwise_affine=False)
        self.k_norm = nn.LayerNorm(self.head_dim, elementwise_affine=False)

        # RoPE
        if use_rope:
            self.rope = RotaryPositionalEmbedding(
                dim=self.head_dim,
                max_seq_len=max_seq_len,
            )
        else:
            self.rope = None

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        value_embed: Optional[torch.Tensor] = None,
        ve_gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor (batch, seq_len, n_embd)
            attention_mask: Optional attention mask (batch, seq_len, seq_len)
            value_embed: Optional value embedding to mix into V (seq_len, n_embd)
                         or (vocab_size, n_embd) that has already been gathered
            ve_gate: Optional gate scalar for value embedding mixing

        Returns:
            Output tensor (batch, seq_len, n_embd)
        """
        B, T, C = x.shape

        # QKV projection
        qkv = self.c_attn(x)  # (B, T, 3*C)
        q, k, v = qkv.split(self.n_embd, dim=-1)

        # Mix in value embeddings if provided
        if value_embed is not None and ve_gate is not None:
            v = v + ve_gate * value_embed

        # Reshape to (B, T, n_head, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim)
        k = k.view(B, T, self.n_head, self.head_dim)
        v = v.view(B, T, self.n_head, self.head_dim)

        # QK normalization (per head)
        q = self.q_norm(q)
        k = self.k_norm(k)

        # Apply RoPE if enabled
        if self.rope is not None:
            q, k = apply_rope(q, k, self.rope)

        # Transpose to (B, n_head, T, head_dim) for attention
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Compute attention
        if self.use_flash:
            # Use Flash Attention (PyTorch 2.0+)
            # Causal mask is automatically applied for autoregressive models
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attention_mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=(attention_mask is None),  # Use causal mask if no explicit mask
            )
        else:
            # Manual attention computation
            # Scale: 1/sqrt(head_dim)
            scale = 1.0 / math.sqrt(self.head_dim)
            attn = (q @ k.transpose(-2, -1)) * scale  # (B, n_head, T, T)

            # Apply causal mask
            if attention_mask is None:
                # Create causal mask
                causal_mask = torch.triu(
                    torch.ones(T, T, device=x.device, dtype=torch.bool),
                    diagonal=1
                )
                attn = attn.masked_fill(causal_mask, float('-inf'))
            else:
                attn = attn.masked_fill(~attention_mask, float('-inf'))

            # Softmax and dropout
            attn = F.softmax(attn, dim=-1)
            attn = self.attn_dropout(attn)

            # Weighted sum
            y = attn @ v  # (B, n_head, T, head_dim)

        # Transpose back and reshape
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # Output projection
        y = self.c_proj(y)
        y = self.resid_dropout(y)

        return y


class MLP(nn.Module):
    """MLP with ReLU squared activation.

    When ``use_fused=True`` and the fused Triton kernel is available, the
    forward pass executes ``relu(x @ w_fc^T)^2 @ w_proj^T`` as a single
    fused operation (skipping the separate activation and intermediate
    allocation).  The fused path requires ``bias=False`` on both linears;
    if biases are present or the kernel is unavailable the module
    transparently falls back to the standard sequential path.

    Args:
        n_embd: Embedding dimension
        expansion_factor: Hidden layer expansion factor (default: 4)
        bias: Whether to use bias
        dropout: Dropout probability
        use_fused: Whether to use fused Triton kernel when available
    """

    def __init__(
        self,
        n_embd: int,
        expansion_factor: int = 4,
        bias: bool = False,
        dropout: float = 0.0,
        use_fused: bool = False,
    ):
        super().__init__()
        hidden_dim = expansion_factor * n_embd

        self.c_fc = nn.Linear(n_embd, hidden_dim, bias=bias)
        self.activation = ReLUSquared()
        self.c_proj = nn.Linear(hidden_dim, n_embd, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.use_fused = use_fused

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor (batch, seq_len, n_embd)

        Returns:
            Output tensor (batch, seq_len, n_embd)
        """
        # Attempt fused path: Linear -> ReLU^2 -> Linear in one shot.
        # Requirements: use_fused=True, no bias on either linear, kernel importable.
        if self.use_fused and self.c_fc.bias is None and self.c_proj.bias is None:
            fn = _get_fused_linear_relu_sq()
            if fn is not None:
                x = fn(x, self.c_fc.weight, self.c_proj.weight)
                x = self.dropout(x)
                return x

        # Standard sequential path
        x = self.c_fc(x)
        x = self.activation(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """Transformer block with pre-norm architecture.

    Args:
        n_embd: Embedding dimension
        n_head: Number of attention heads
        expansion_factor: MLP expansion factor
        bias: Whether to use bias
        dropout: Dropout probability
        use_rope: Whether to use RoPE
        max_seq_len: Maximum sequence length
        use_fused_mlp: Whether to use fused Triton kernel in the MLP
    """

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        expansion_factor: int = 4,
        bias: bool = False,
        dropout: float = 0.0,
        use_rope: bool = True,
        max_seq_len: int = 2048,
        use_fused_mlp: bool = False,
    ):
        super().__init__()

        # Layer norms
        self.ln_1 = nn.LayerNorm(n_embd, bias=bias)
        self.ln_2 = nn.LayerNorm(n_embd, bias=bias)

        # Attention
        self.attn = QKNormAttention(
            n_embd=n_embd,
            n_head=n_head,
            bias=bias,
            dropout=dropout,
            use_rope=use_rope,
            max_seq_len=max_seq_len,
        )

        # MLP
        self.mlp = MLP(
            n_embd=n_embd,
            expansion_factor=expansion_factor,
            bias=bias,
            dropout=dropout,
            use_fused=use_fused_mlp,
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        value_embed: Optional[torch.Tensor] = None,
        ve_gate: Optional[torch.Tensor] = None,
        resid_lambda: float = 1.0,
        x0: Optional[torch.Tensor] = None,
        x0_lambda: float = 0.0,
        sa_lambda_qkv: float = 1.0,
        sa_lambda_out: float = 1.0,
        bigram_lambda: float = 0.0,
    ) -> torch.Tensor:
        """Forward pass with pre-norm, residual connections, and optional modulations.

        Args:
            x: Input tensor (batch, seq_len, n_embd)
            attention_mask: Optional attention mask
            value_embed: Optional value embedding for V mixing
            ve_gate: Optional gate for value embedding
            resid_lambda: Per-layer residual scaling factor
            x0: Initial normalized embedding for skip connections
            x0_lambda: Scaling factor for x0 skip connection
            sa_lambda_qkv: Scaling factor for attention QKV
            sa_lambda_out: Scaling factor for attention output
            bigram_lambda: Scaling factor for bigram-like residual

        Returns:
            Output tensor (batch, seq_len, n_embd)
        """
        # Attention with pre-norm and residual
        ln_x = self.ln_1(x)
        attn_out = self.attn(
            ln_x * sa_lambda_qkv,
            attention_mask,
            value_embed=value_embed,
            ve_gate=ve_gate,
        )
        attn_out = attn_out * sa_lambda_out
        x = resid_lambda * x + attn_out

        # Add x0 skip connection if provided
        if x0 is not None:
            x = x + x0_lambda * x0

        # MLP with pre-norm and residual
        x = resid_lambda * x + self.mlp(self.ln_2(x))

        return x
