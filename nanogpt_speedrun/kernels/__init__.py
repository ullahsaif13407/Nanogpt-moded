"""Fused Triton kernels for critical operations.

Provides:
  - FusedLinearReLUSquare: Fused MLP forward/backward (Linear -> ReLU^2 -> Linear)
  - FusedSoftcappedCrossEntropy: Softcapped logit cross-entropy without full materialization
  - xxt_kernel / ba_plus_cAA_kernel: Helper kernels for Polar Express orthogonalization

All kernels include pure PyTorch fallbacks when Triton is not available.
"""

from .fused_ops import (
    HAS_TRITON,
    fused_linear_relu_sq,
    FusedLinearReLUSquare,
    fused_softcapped_cross_entropy,
    FusedSoftcappedCrossEntropy,
    xxt,
    ba_plus_cAA,
)

__all__ = [
    "HAS_TRITON",
    "fused_linear_relu_sq",
    "FusedLinearReLUSquare",
    "fused_softcapped_cross_entropy",
    "FusedSoftcappedCrossEntropy",
    "xxt",
    "ba_plus_cAA",
]
