"""Rotary Positional Embedding (RoPE) with YaRN scaling and paired head support."""

import torch
import torch.nn as nn
import math


class RotaryPositionalEmbedding(nn.Module):
    """Rotary Positional Embedding with YaRN dynamic scaling and paired head support.

    Args:
        dim: Dimension of the embeddings (should be even)
        max_seq_len: Maximum sequence length
        base: Base for frequency calculation (default: 10000)
        yarn_scale: YaRN scaling factor (default: 1.0, >1.0 for longer sequences)
        paired: Whether to use paired (interleaved even/odd) positions
    """

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 2048,
        base: int = 10000,
        yarn_scale: float = 1.0,
        paired: bool = False,
    ):
        super().__init__()
        assert dim % 2 == 0, f"Dimension must be even, got {dim}"

        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        self.yarn_scale = yarn_scale
        self.paired = paired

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
        if self.paired:
            # Paired mode: interleave even/odd position indices
            # For position t, even heads get 2*t and odd heads get 2*t+1
            t_base = torch.arange(seq_len, device=self.inv_freq.device).float()
            t_even = 2.0 * t_base
            t_odd = 2.0 * t_base + 1.0

            # Compute frequencies for even and odd positions
            freqs_even = torch.outer(t_even, self.inv_freq)  # (seq_len, dim/2)
            freqs_odd = torch.outer(t_odd, self.inv_freq)    # (seq_len, dim/2)

            # Concatenate for full dim
            freqs_even = torch.cat([freqs_even, freqs_even], dim=-1)  # (seq_len, dim)
            freqs_odd = torch.cat([freqs_odd, freqs_odd], dim=-1)     # (seq_len, dim)

            self.register_buffer('cos_even', freqs_even.cos(), persistent=False)
            self.register_buffer('sin_even', freqs_even.sin(), persistent=False)
            self.register_buffer('cos_odd', freqs_odd.cos(), persistent=False)
            self.register_buffer('sin_odd', freqs_odd.sin(), persistent=False)
        else:
            # Standard mode: sequential positions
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

        if self.paired:
            return self._forward_paired(x, seq_len)
        else:
            return self._forward_standard(x, seq_len)

    def _forward_standard(self, x: torch.Tensor, seq_len: int) -> torch.Tensor:
        """Standard (non-paired) RoPE forward pass."""
        # Get cos and sin for current sequence length
        cos = self.cos_cached[:seq_len]  # (seq_len, dim)
        sin = self.sin_cached[:seq_len]  # (seq_len, dim)

        # Reshape for broadcasting with (batch, seq_len, n_heads, head_dim)
        cos = cos.unsqueeze(0).unsqueeze(2)  # (1, seq_len, 1, dim)
        sin = sin.unsqueeze(0).unsqueeze(2)  # (1, seq_len, 1, dim)

        # Apply rotation
        return self._apply_rotation(x, cos, sin)

    def _forward_paired(self, x: torch.Tensor, seq_len: int) -> torch.Tensor:
        """Paired head RoPE forward pass with interleaved even/odd positions.

        For paired heads, even-indexed heads get even position embeddings
        and odd-indexed heads get odd position embeddings.
        """
        cos_even = self.cos_even[:seq_len]  # (seq_len, dim)
        sin_even = self.sin_even[:seq_len]
        cos_odd = self.cos_odd[:seq_len]
        sin_odd = self.sin_odd[:seq_len]

        # Reshape for broadcasting: (1, seq_len, 1, dim)
        cos_even = cos_even.unsqueeze(0).unsqueeze(2)
        sin_even = sin_even.unsqueeze(0).unsqueeze(2)
        cos_odd = cos_odd.unsqueeze(0).unsqueeze(2)
        sin_odd = sin_odd.unsqueeze(0).unsqueeze(2)

        # x has shape (B, T, n_head, head_dim)
        n_head = x.shape[2]

        # Interleave: even heads get even positions, odd heads get odd positions
        # Build cos/sin tensors with alternating values per head
        # Shape target: (1, seq_len, n_head, dim)
        cos_interleaved = torch.zeros(1, seq_len, n_head, x.shape[-1],
                                      device=x.device, dtype=x.dtype)
        sin_interleaved = torch.zeros(1, seq_len, n_head, x.shape[-1],
                                      device=x.device, dtype=x.dtype)

        cos_interleaved[:, :, 0::2, :] = cos_even
        cos_interleaved[:, :, 1::2, :] = cos_odd
        sin_interleaved[:, :, 0::2, :] = sin_even
        sin_interleaved[:, :, 1::2, :] = sin_odd

        return self._apply_rotation(x, cos_interleaved, sin_interleaved)

    def apply_yarn_rescaling(self, old_window: int, new_window: int,
                             alpha: float = 1.0, beta: float = 32.0):
        """Apply YaRN rescaling when attention window changes.

        When the attention window size changes, the RoPE frequencies need to be
        rescaled to maintain proper relative position encoding. This implements
        the YaRN (Yet another RoPE extensioN) method.

        The rescaling interpolates between:
        - Low-frequency components (which are kept unchanged, as they encode
          global position information)
        - High-frequency components (which are linearly interpolated, as they
          encode local position information)

        Args:
            old_window: Previous window size (in tokens)
            new_window: New window size (in tokens)
            alpha: Minimum frequency threshold for interpolation (default: 1.0)
            beta: Maximum frequency threshold for interpolation (default: 32.0)
        """
        if old_window == new_window or old_window == 0 or new_window == 0:
            return

        ratio = old_window / new_window

        # Get base frequencies
        base_inv_freq = 1.0 / (self.base ** (
            torch.arange(0, self.dim, 2, device=self.inv_freq.device).float() / self.dim
        ))

        # Compute wavelengths for each frequency
        # wavelength = 2*pi / freq
        wavelengths = 2.0 * math.pi / base_inv_freq

        # Compute interpolation factor for each frequency based on wavelength
        # Low freq (long wavelength) -> keep original (factor=1)
        # High freq (short wavelength) -> interpolate (factor=ratio)
        # In between -> smooth interpolation
        low_threshold = alpha
        high_threshold = beta

        # Normalized position in [0, 1] range between thresholds
        t = (wavelengths / (2.0 * math.pi * new_window) - low_threshold) / (
            high_threshold - low_threshold
        )
        t = t.clamp(0.0, 1.0)

        # Smooth interpolation: keep original for low freq, scale for high freq
        # factor=1 means keep original, factor=ratio means full interpolation
        factor = (1.0 - t) * ratio + t * 1.0

        # Apply rescaling
        new_inv_freq = base_inv_freq / factor

        # Apply YaRN scale if present
        if self.yarn_scale > 1.0:
            new_inv_freq = new_inv_freq / self.yarn_scale

        self.inv_freq.copy_(new_inv_freq)

        # Recompute cached frequencies
        self._precompute_freqs(self._cached_seq_len)

    @staticmethod
    def _apply_rotation(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Apply rotary transformation to input.

        Rotation formula:
            [x1, x2] -> [x1*cos - x2*sin, x1*sin + x2*cos]

        Args:
            x: Input tensor (batch, seq_len, n_heads, head_dim)
            cos: Cosine values, broadcastable to x shape
            sin: Sine values, broadcastable to x shape

        Returns:
            Rotated tensor
        """
        # Split into first half and second half
        x1, x2 = x.chunk(2, dim=-1)
        cos1, cos2 = cos.chunk(2, dim=-1)
        sin1, sin2 = sin.chunk(2, dim=-1)

        # Apply rotation
        # Real part: x1*cos - x2*sin
        # Imaginary part: x1*sin + x2*cos
        rotated = torch.cat([
            x1 * cos1 - x2 * sin1,
            x1 * sin2 + x2 * cos2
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
