"""Rotary Positional Embedding (RoPE) with YaRN scaling."""

import torch
import torch.nn as nn
import math


class RotaryPositionalEmbedding(nn.Module):
    """Rotary Positional Embedding with YaRN dynamic scaling.

    Args:
        dim: Dimension of the embeddings (should be even)
        max_seq_len: Maximum sequence length
        base: Base for frequency calculation (default: 10000)
        yarn_scale: YaRN scaling factor (default: 1.0, >1.0 for longer sequences)
    """

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 2048,
        base: int = 10000,
        yarn_scale: float = 1.0,
    ):
        super().__init__()
        assert dim % 2 == 0, f"Dimension must be even, got {dim}"

        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        self.yarn_scale = yarn_scale

        # Precompute frequencies
        # theta_i = base^(-2i/dim) for i in [0, dim/2)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))

        # Apply YaRN scaling
        if yarn_scale > 1.0:
            inv_freq = inv_freq / yarn_scale

        self.register_buffer('inv_freq', inv_freq)

        # Precompute cos and sin for all positions
        self._precompute_freqs(max_seq_len)

    def _precompute_freqs(self, seq_len: int):
        """Precompute cos and sin values for all positions.

        Args:
            seq_len: Sequence length to precompute for
        """
        # Position indices [0, 1, 2, ..., seq_len-1]
        t = torch.arange(seq_len, device=self.inv_freq.device).float()

        # Compute outer product: t[i] * inv_freq[j]
        # Shape: (seq_len, dim/2)
        freqs = torch.outer(t, self.inv_freq)

        # Concatenate to get shape (seq_len, dim)
        # Each frequency is repeated twice for (x, y) pairs
        freqs = torch.cat([freqs, freqs], dim=-1)

        self.register_buffer('cos_cached', freqs.cos(), persistent=False)
        self.register_buffer('sin_cached', freqs.sin(), persistent=False)
        self._cached_seq_len = seq_len

    def forward(self, x: torch.Tensor, seq_len: int = None) -> torch.Tensor:
        """Apply rotary embeddings to input tensor.

        Args:
            x: Input tensor of shape (batch, seq_len, n_heads, head_dim)
            seq_len: Sequence length (if None, use x.shape[1])

        Returns:
            Tensor with rotary embeddings applied
        """
        if seq_len is None:
            seq_len = x.shape[1]

        # Recompute if sequence is longer than cached
        if seq_len > self._cached_seq_len:
            self._precompute_freqs(seq_len)

        # Get cos and sin for current sequence length
        cos = self.cos_cached[:seq_len]  # (seq_len, dim)
        sin = self.sin_cached[:seq_len]  # (seq_len, dim)

        # Reshape for broadcasting with (batch, seq_len, n_heads, head_dim)
        cos = cos.unsqueeze(0).unsqueeze(2)  # (1, seq_len, 1, dim)
        sin = sin.unsqueeze(0).unsqueeze(2)  # (1, seq_len, 1, dim)

        # Apply rotation
        return self._apply_rotation(x, cos, sin)

    @staticmethod
    def _apply_rotation(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Apply rotary transformation to input.

        Rotation formula:
            [x1, x2] -> [x1*cos - x2*sin, x1*sin + x2*cos]

        Args:
            x: Input tensor (batch, seq_len, n_heads, head_dim)
            cos: Cosine values (1, seq_len, 1, head_dim)
            sin: Sine values (1, seq_len, 1, head_dim)

        Returns:
            Rotated tensor
        """
        # Split into first half and second half
        x1, x2 = x.chunk(2, dim=-1)

        # Apply rotation
        # Real part: x1*cos - x2*sin
        # Imaginary part: x1*sin + x2*cos
        rotated = torch.cat([
            x1 * cos - x2 * sin,
            x1 * sin + x2 * cos
        ], dim=-1)

        return rotated


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    rope: RotaryPositionalEmbedding
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to query and key tensors.

    Args:
        q: Query tensor (batch, seq_len, n_heads, head_dim)
        k: Key tensor (batch, seq_len, n_heads, head_dim)
        rope: RoPE module

    Returns:
        tuple: (rotated_q, rotated_k)
    """
    seq_len = q.shape[1]
    q = rope(q, seq_len)
    k = rope(k, seq_len)
    return q, k
