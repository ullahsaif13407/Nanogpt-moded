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


# Window size is measured in blocks of 128 tokens
WINDOW_BLOCK_SIZE = 128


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


def _build_sliding_window_mask(
    T: int,
    window_size: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build a causal sliding window attention mask.

    The mask allows each position to attend only to the most recent
    `window_size * WINDOW_BLOCK_SIZE` positions (including itself), while
    maintaining causality (no attending to future positions).

    Args:
        T: Sequence length
        window_size: Window size in blocks of 128 tokens
        device: Device to create mask on
        dtype: Data type for the mask (should match attention dtype)

    Returns:
        Float attention mask of shape (1, 1, T, T) where 0.0 means
        allowed and -inf means blocked. Compatible with
        scaled_dot_product_attention's attn_mask parameter.
    """
    window_tokens = window_size * WINDOW_BLOCK_SIZE

    # Build causal mask: positions can only attend to earlier positions
    # row i can attend to columns j where j <= i
    row_idx = torch.arange(T, device=device).unsqueeze(1)  # (T, 1)
    col_idx = torch.arange(T, device=device).unsqueeze(0)  # (1, T)

    # Causal: col <= row
    causal = col_idx <= row_idx

    # Sliding window: col >= row - window_tokens + 1
    window = col_idx >= (row_idx - window_tokens + 1)

    # Combined mask
    mask = causal & window

    # Convert to float mask for SDPA: 0 for allowed, -inf for blocked
    float_mask = torch.where(mask, torch.tensor(0.0, device=device, dtype=dtype),
                             torch.tensor(float('-inf'), device=device, dtype=dtype))

    return float_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, T, T)


class QKNormAttention(nn.Module):
    """Multi-head attention with QK normalization, optional RoPE, and sliding window.

    Args:
        n_embd: Embedding dimension
        n_head: Number of attention heads
        bias: Whether to use bias in projections
        dropout: Dropout probability
        use_rope: Whether to use rotary positional embeddings
        max_seq_len: Maximum sequence length for RoPE
        use_flash: Whether to use Flash Attention (if available)
        use_attn_gate: Whether to use learned attention gating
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
        use_attn_gate: bool = False,
    ):
        super().__init__()
        assert n_embd % n_head == 0, f"n_embd ({n_embd}) must be divisible by n_head ({n_head})"

        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.dropout = dropout
        self.use_rope = use_rope
        self.use_flash = use_flash and hasattr(F, 'scaled_dot_product_attention')
        self.use_attn_gate = use_attn_gate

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

        # Attention gating: per-head gate based on first 12 dimensions of input
        if use_attn_gate:
            self.attn_gate_w = nn.Parameter(torch.zeros(n_head, 12))
        else:
            self.attn_gate_w = None

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        value_embed: Optional[torch.Tensor] = None,
        ve_gate: Optional[torch.Tensor] = None,
        window_size: Optional[int] = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor (batch, seq_len, n_embd)
            attention_mask: Optional attention mask (batch, seq_len, seq_len)
            value_embed: Optional value embedding to mix into V (seq_len, n_embd)
                         or (vocab_size, n_embd) that has already been gathered
            ve_gate: Optional gate scalar for value embedding mixing
            window_size: Optional sliding window size in blocks of 128 tokens.
                         If None, full causal attention is used.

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

        # Build sliding window mask if needed
        use_window = window_size is not None and (window_size * WINDOW_BLOCK_SIZE) < T
        if use_window:
            window_mask = _build_sliding_window_mask(
                T, window_size, device=x.device, dtype=q.dtype
            )
            # If there's an existing attention mask, combine them
            if attention_mask is not None:
                window_mask = window_mask + attention_mask
        elif attention_mask is not None:
            window_mask = attention_mask
        else:
            window_mask = None

        # Compute attention
        if self.use_flash:
            if window_mask is not None:
                y = F.scaled_dot_product_attention(
                    q, k, v,
                    attn_mask=window_mask,
                    dropout_p=self.dropout if self.training else 0.0,
                    is_causal=False,
                )
            else:
                y = F.scaled_dot_product_attention(
                    q, k, v,
                    dropout_p=self.dropout if self.training else 0.0,
                    is_causal=True,
                )
        else:
            # Manual attention computation
            scale = 1.0 / math.sqrt(self.head_dim)
            attn = (q @ k.transpose(-2, -1)) * scale  # (B, n_head, T, T)

            if window_mask is not None:
                attn = attn + window_mask
            else:
                # Create causal mask
                causal_mask = torch.triu(
                    torch.ones(T, T, device=x.device, dtype=torch.bool),
                    diagonal=1
                )
                attn = attn.masked_fill(causal_mask, float('-inf'))

            # Softmax and dropout
            attn = F.softmax(attn, dim=-1)
            attn = self.attn_dropout(attn)

            # Weighted sum
            y = attn @ v  # (B, n_head, T, head_dim)

        # Transpose back: (B, T, n_head, head_dim)
        y = y.transpose(1, 2).contiguous()

        # Apply attention gating if enabled
        if self.attn_gate_w is not None:
            # Use first 12 dimensions of input for gating
            gate_input = x[:, :, :12]  # (B, T, 12)
            # Linear projection per head: (B, T, 12) @ (12, n_head) -> (B, T, n_head)
            gate = torch.sigmoid(gate_input @ self.attn_gate_w.t())  # (B, T, n_head)
            gate = gate.unsqueeze(-1)  # (B, T, n_head, 1)
            y = y * gate

        # Reshape to (B, T, C)
        y = y.view(B, T, C)

        # Output projection
        y = self.c_proj(y)
        y = self.resid_dropout(y)

        return y


class PairedHeadAttention(QKNormAttention):
    """Multi-head attention with paired heads.

    In paired head attention, Q and K heads are paired: 2 Q heads share
    position info but each has independent K. The head_dim is doubled for
    Q/K (128*2=256) but halved for the pair. V heads operate independently
    at normal head_dim. Sequence length is effectively doubled for paired heads.

    Args:
        n_embd: Embedding dimension
        n_head: Number of attention heads (must be even for pairing)
        bias: Whether to use bias in projections
        dropout: Dropout probability
        use_rope: Whether to use rotary positional embeddings
        max_seq_len: Maximum sequence length for RoPE
        use_flash: Whether to use Flash Attention
        use_attn_gate: Whether to use learned attention gating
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
        use_attn_gate: bool = False,
    ):
        # n_head must be even for pairing
        assert n_head % 2 == 0, f"n_head ({n_head}) must be even for paired head attention"

        super().__init__(
            n_embd=n_embd,
            n_head=n_head,
            bias=bias,
            dropout=dropout,
            use_rope=use_rope,
            max_seq_len=max_seq_len,
            use_flash=use_flash,
            use_attn_gate=use_attn_gate,
        )

        self.paired_heads = n_head // 2
        self.paired_head_dim = self.head_dim * 2  # doubled for Q/K

        # Paired QK norm operates on doubled head_dim
        self.q_norm_paired = nn.LayerNorm(self.paired_head_dim, elementwise_affine=False)
        self.k_norm_paired = nn.LayerNorm(self.paired_head_dim, elementwise_affine=False)

        # Paired RoPE with interleaved even/odd positions
        if use_rope:
            self.rope_paired = RotaryPositionalEmbedding(
                dim=self.paired_head_dim,
                max_seq_len=max_seq_len,
                paired=True,
            )
        else:
            self.rope_paired = None

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        value_embed: Optional[torch.Tensor] = None,
        ve_gate: Optional[torch.Tensor] = None,
        window_size: Optional[int] = None,
    ) -> torch.Tensor:
        """Forward pass with paired head attention.

        Paired heads reshape Q/K to have n_head//2 heads with 2x head_dim,
        effectively pairing adjacent heads. V uses the full head count at
        normal head_dim, but is reshaped to match the 2x sequence length
        used by the paired Q/K computation.

        Args:
            x: Input tensor (batch, seq_len, n_embd)
            attention_mask: Optional attention mask
            value_embed: Optional value embedding to mix into V
            ve_gate: Optional gate scalar for value embedding mixing
            window_size: Optional sliding window size in blocks of 128 tokens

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

        # --- Paired Q/K: reshape to (B, T, n_head//2, head_dim*2) ---
        # Each pair of adjacent heads is merged into one wider head
        q = q.view(B, T, self.paired_heads, self.paired_head_dim)
        k = k.view(B, T, self.paired_heads, self.paired_head_dim)

        # QK normalization on paired heads
        q = self.q_norm_paired(q)
        k = self.k_norm_paired(k)

        # Apply paired RoPE (with interleaved even/odd positions)
        if self.rope_paired is not None:
            q, k = apply_rope(q, k, self.rope_paired)

        # --- V: reshape to doubled sequence, halved heads ---
        # V stays at normal head_dim but we reshape to match paired attention
        # (B, T, n_head, head_dim) -> (B, T*2, n_head//2, head_dim)
        v = v.view(B, T, self.n_head, self.head_dim)

        # Interleave pairs: split even/odd heads, stack along T dimension
        # v_even: heads 0, 2, 4, ... -> (B, T, n_head//2, head_dim)
        # v_odd:  heads 1, 3, 5, ... -> (B, T, n_head//2, head_dim)
        v_even = v[:, :, 0::2, :]  # (B, T, n_head//2, head_dim)
        v_odd = v[:, :, 1::2, :]   # (B, T, n_head//2, head_dim)

        # Interleave along T: [v_even[0], v_odd[0], v_even[1], v_odd[1], ...]
        # Shape: (B, T*2, n_head//2, head_dim)
        v_paired = torch.stack([v_even, v_odd], dim=2)  # (B, T, 2, n_head//2, head_dim)
        v_paired = v_paired.view(B, T * 2, self.paired_heads, self.head_dim)

        # --- Transpose to (B, heads, seq, dim) for attention ---
        q = q.transpose(1, 2)  # (B, n_head//2, T, head_dim*2)
        k = k.transpose(1, 2)  # (B, n_head//2, T, head_dim*2)
        v_paired = v_paired.transpose(1, 2)  # (B, n_head//2, T*2, head_dim)

        # --- Split paired Q/K back for attention with doubled sequence ---
        # Each paired head (dim=head_dim*2) splits into two heads along T
        # Q: (B, n_head//2, T, head_dim*2) -> (B, n_head//2, T*2, head_dim)
        q1, q2 = q.chunk(2, dim=-1)  # each (B, n_head//2, T, head_dim)
        k1, k2 = k.chunk(2, dim=-1)  # each (B, n_head//2, T, head_dim)

        # Interleave q1/q2 and k1/k2 along sequence dimension
        q_interleaved = torch.stack([q1, q2], dim=3)  # (B, n_head//2, T, 2, head_dim)
        q_interleaved = q_interleaved.view(B, self.paired_heads, T * 2, self.head_dim)

        k_interleaved = torch.stack([k1, k2], dim=3)
        k_interleaved = k_interleaved.view(B, self.paired_heads, T * 2, self.head_dim)

        # --- Build sliding window mask for 2*T sequence ---
        T2 = T * 2
        use_window = window_size is not None and (window_size * WINDOW_BLOCK_SIZE * 2) < T2
        if use_window:
            window_mask = _build_sliding_window_mask(
                T2, window_size * 2, device=x.device, dtype=q_interleaved.dtype
            )
        else:
            window_mask = None

        # --- Compute attention on doubled sequence ---
        if self.use_flash:
            if window_mask is not None:
                y = F.scaled_dot_product_attention(
                    q_interleaved, k_interleaved, v_paired,
                    attn_mask=window_mask,
                    dropout_p=self.dropout if self.training else 0.0,
                    is_causal=False,
                )
            else:
                y = F.scaled_dot_product_attention(
                    q_interleaved, k_interleaved, v_paired,
                    dropout_p=self.dropout if self.training else 0.0,
                    is_causal=True,
                )
        else:
            scale = 1.0 / math.sqrt(self.head_dim)
            attn = (q_interleaved @ k_interleaved.transpose(-2, -1)) * scale

            if window_mask is not None:
                attn = attn + window_mask
            else:
                causal_mask = torch.triu(
                    torch.ones(T2, T2, device=x.device, dtype=torch.bool),
                    diagonal=1
                )
                attn = attn.masked_fill(causal_mask, float('-inf'))

            attn = F.softmax(attn, dim=-1)
            attn = self.attn_dropout(attn)
            y = attn @ v_paired  # (B, n_head//2, T*2, head_dim)

        # --- Reshape output back to (B, T, n_head, head_dim) ---
        # y: (B, n_head//2, T*2, head_dim)
        y = y.transpose(1, 2)  # (B, T*2, n_head//2, head_dim)

        # De-interleave: split even/odd positions back to separate heads
        y = y.view(B, T, 2, self.paired_heads, self.head_dim)
        y_even = y[:, :, 0, :, :]  # (B, T, n_head//2, head_dim)
        y_odd = y[:, :, 1, :, :]   # (B, T, n_head//2, head_dim)

        # Reconstruct full head dimension by interleaving pairs
        y_full = torch.zeros(B, T, self.n_head, self.head_dim,
                             device=x.device, dtype=x.dtype)
        y_full[:, :, 0::2, :] = y_even
        y_full[:, :, 1::2, :] = y_odd

        # Apply attention gating if enabled
        if self.attn_gate_w is not None:
            gate_input = x[:, :, :12]  # (B, T, 12)
            gate = torch.sigmoid(gate_input @ self.attn_gate_w.t())  # (B, T, n_head)
            gate = gate.unsqueeze(-1)  # (B, T, n_head, 1)
            y_full = y_full * gate

        # Reshape to (B, T, C)
        y_full = y_full.contiguous().view(B, T, C)

        # Output projection
        y_full = self.c_proj(y_full)
        y_full = self.resid_dropout(y_full)

        return y_full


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


# Default configuration for paired head layers and long window layers
PAIRED_HEAD_LAYERS = {0, 2, 5, 9}
LONG_WINDOW_LAYERS = {3, 10}


class TransformerBlock(nn.Module):
    """Transformer block with pre-norm architecture, sliding window, and optional paired heads.

    Args:
        n_embd: Embedding dimension
        n_head: Number of attention heads
        expansion_factor: MLP expansion factor
        bias: Whether to use bias
        dropout: Dropout probability
        use_rope: Whether to use RoPE
        max_seq_len: Maximum sequence length
        use_fused_mlp: Whether to use fused Triton kernel in the MLP
        is_paired_head: Whether this layer uses paired head attention
        use_attn_gate: Whether to use learned attention gating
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
        is_paired_head: bool = False,
        use_attn_gate: bool = False,
    ):
        super().__init__()

        self.is_paired_head = is_paired_head

        # Layer norms
        self.ln_1 = nn.LayerNorm(n_embd, bias=bias)
        self.ln_2 = nn.LayerNorm(n_embd, bias=bias)

        # Attention: paired or standard
        if is_paired_head:
            self.attn = PairedHeadAttention(
                n_embd=n_embd,
                n_head=n_head,
                bias=bias,
                dropout=dropout,
                use_rope=use_rope,
                max_seq_len=max_seq_len,
                use_attn_gate=use_attn_gate,
            )
        else:
            self.attn = QKNormAttention(
                n_embd=n_embd,
                n_head=n_head,
                bias=bias,
                dropout=dropout,
                use_rope=use_rope,
                max_seq_len=max_seq_len,
                use_attn_gate=use_attn_gate,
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
        window_size: Optional[int] = None,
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
            window_size: Sliding window size in blocks of 128 tokens.
                         If None, full causal attention is used.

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
            window_size=window_size,
        )
        attn_out = attn_out * sa_lambda_out
        x = resid_lambda * x + attn_out

        # Add x0 skip connection if provided
        if x0 is not None:
            x = x + x0_lambda * x0

        # MLP with pre-norm and residual
        x = resid_lambda * x + self.mlp(self.ln_2(x))

        return x
