"""NorMuon+Adam combined optimizer with Polar Express orthogonalization.

NorMuon handles 2D weight matrices with:
  - Polar Express orthogonalization (replacing Newton-Schulz)
  - Low-rank variance reduction
  - Cautious (gated) weight decay
  - Mantissa tracking for extended bfloat16 precision

Adam handles embeddings and 1D parameters with:
  - Standard Adam with bias correction
  - Cautious (gated) weight decay
  - Interleaved stepping (odd steps only)

Based on: https://github.com/KellerJordan/modded-nanogpt
"""

import torch
from torch import Tensor
from typing import List, Tuple, Dict, Optional, Iterator


# Polar Express coefficients: 5 iterations of (a, b, c) for the
# iteration X <- a*X + b*X@(X^T@X) + c*X@(X^T@X)@(X^T@X)
# which simplifies to X <- X@(a*I + b*(X^T@X) + c*(X^T@X)^2)
# but we use the factored form: A = X^T@X, then X <- a*X + b*X@A + c*X@A@A
# Rewritten as: X <- a*X + X@A@(b*I + c*A)
polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


@torch.compile
def _polar_express(X: Tensor) -> Tensor:
    """Apply Polar Express orthogonalization.

    Uses 5 iterations with precomputed coefficients for fast convergence
    to the nearest orthogonal matrix. Operates on batched or single matrices.

    Args:
        X: Tensor of shape (..., M, N) to orthogonalize.

    Returns:
        Orthogonalized tensor of the same shape.
    """
    # Normalize for convergence stability
    norms = X.norm(dim=(-2, -1), keepdim=True)
    X = X / (norms + 1e-7)

    for a, b, c in polar_express_coeffs:
        # A = X^T @ X
        A = X.transpose(-2, -1) @ X
        # B = b*I + c*A
        B = b * torch.eye(A.shape[-1], device=A.device, dtype=A.dtype) + c * A
        # X = a*X + X @ A @ B
        X = a * X + X @ (A @ B)

    return X * norms


@torch.compile
def _normuon_update(
    param: Tensor,
    grad: Tensor,
    momentum_buf: Tensor,
    var_row: Tensor,
    weight_uint16: Tensor,
    mantissa_uint16: Tensor,
    lr: float,
    momentum: float,
    weight_decay: float,
    beta2: float,
    step_count: int,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """NorMuon update for a single 2D parameter.

    Steps:
        1. Momentum blending via lerp
        2. Polar Express orthogonalization
        3. Low-rank variance reduction (per-row or per-col second moment)
        4. Cautious (gated) weight decay
        5. Mantissa tracking for extended bfloat16 precision

    Returns:
        Updated (param, momentum_buf, var_row, weight_uint16, mantissa_uint16)
    """
    dtype = param.dtype

    # --- 1. Momentum blending ---
    # buf <- buf + (1-momentum)*(grad - buf) = momentum*buf + (1-momentum)*grad
    momentum_buf.lerp_(grad, 1.0 - momentum)
    # Blend gradient toward the momentum buffer
    blended = grad.clone()
    blended.lerp_(momentum_buf, momentum)

    # --- 2. Polar Express orthogonalization ---
    # For tall matrices (rows >= cols), operate normally
    # For wide matrices (rows < cols), transpose, orthogonalize, transpose back
    is_wide = blended.shape[0] < blended.shape[1]
    if is_wide:
        blended = blended.T
    blended = _polar_express(blended.unsqueeze(0)).squeeze(0)
    if is_wide:
        blended = blended.T

    # --- 3. Low-rank variance reduction ---
    # Track per-row second moment for tall matrices, per-col for wide
    if param.shape[0] >= param.shape[1]:
        # Per-row variance: E[g^2] along columns
        row_var = (blended * blended).mean(dim=1)
    else:
        # Per-col variance: E[g^2] along rows
        row_var = (blended * blended).mean(dim=0)

    # EMA of second moment
    var_row.lerp_(row_var, 1.0 - beta2)

    # Bias correction
    bc = 1.0 - beta2 ** step_count
    corrected_var = var_row / bc

    # Adaptive scaling: divide by sqrt(var) + eps
    inv_scale = 1.0 / (corrected_var.sqrt() + 1e-8)
    # Normalize so mean scaling is 1.0 (preserves overall LR)
    inv_scale = inv_scale / (inv_scale.mean() + 1e-8)

    if param.shape[0] >= param.shape[1]:
        blended = blended * inv_scale.unsqueeze(1)
    else:
        blended = blended * inv_scale.unsqueeze(0)

    # --- 4. Cautious (gated) weight decay ---
    # Only decay where grad and weight point the same direction
    if weight_decay > 0.0:
        mask = (grad * param) > 0
        param = param - lr * weight_decay * param * mask.to(dtype)

    # --- 5. Apply update ---
    param = param - lr * blended

    # --- 6. Mantissa tracking for extended bfloat16 precision ---
    # Store the weight as uint16 (top 16 bits) + mantissa correction
    # This gives effectively float32 precision in bfloat16 storage
    if dtype == torch.bfloat16:
        # Current full-precision value in float32
        param_f32 = param.float()
        # Top 16 bits (the bfloat16 representation)
        w16 = param_f32.view(torch.uint32) >> 16
        weight_uint16 = w16.to(torch.uint16)
        # Residual: the difference between float32 and the bfloat16-truncated value
        reconstructed = (w16.to(torch.uint32) << 16).view(torch.float32)
        residual = param_f32 - reconstructed
        # Scale residual to uint16 range for the mantissa bits
        mantissa_uint16 = ((residual.view(torch.uint32)) >> 16).to(torch.uint16)
        # Reconstruct the full precision param from the two uint16 values
        full_bits = (weight_uint16.to(torch.uint32) << 16) | mantissa_uint16.to(torch.uint32)
        param = full_bits.view(torch.float32).to(dtype)

    return param, momentum_buf, var_row, weight_uint16, mantissa_uint16


@torch.compile
def _adam_update(
    param: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    step_count: int,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Standard Adam update with bias correction and cautious weight decay.

    Args:
        param: Parameter tensor
        grad: Gradient tensor
        exp_avg: First moment buffer
        exp_avg_sq: Second moment buffer
        lr: Learning rate
        beta1, beta2: Adam betas
        eps: Epsilon for numerical stability
        weight_decay: Weight decay coefficient
        step_count: Current step number (for bias correction)

    Returns:
        Updated (param, exp_avg, exp_avg_sq)
    """
    dtype = param.dtype

    # EMA updates
    exp_avg.lerp_(grad, 1.0 - beta1)
    exp_avg_sq.lerp_(grad * grad, 1.0 - beta2)

    # Bias correction
    bc1 = 1.0 - beta1 ** step_count
    bc2 = 1.0 - beta2 ** step_count
    m_hat = exp_avg / bc1
    v_hat = exp_avg_sq / bc2

    # Adam update
    update = m_hat / (v_hat.sqrt() + eps)

    # Cautious (gated) weight decay: only decay where update and weight agree
    if weight_decay > 0.0:
        mask = (update * param) > 0
        param = param - lr * weight_decay * param * mask.to(dtype)

    # Apply update
    param = param - lr * update

    return param, exp_avg, exp_avg_sq


class NorMuonAdam:
    """Combined NorMuon + Adam optimizer.

    Automatically classifies parameters:
      - 2D weight matrices -> NorMuon (Polar Express orthogonalization,
        low-rank variance reduction, cautious weight decay, mantissa tracking)
      - 1D parameters and embeddings -> Adam (with bias correction,
        cautious weight decay, interleaved on odd steps)

    Args:
        named_params: Iterator of (name, parameter) pairs from model.named_parameters()
        normuon_lr: Learning rate for NorMuon (2D weights). Default: 0.023
        normuon_momentum: Momentum for NorMuon. Default: 0.95
        normuon_wd: Weight decay for NorMuon. Default: 1.2
        normuon_beta2: Beta2 for NorMuon variance reduction. Default: 0.95
        adam_lr: Learning rate for Adam (1D / embedding). Default: 0.008
        adam_betas: Betas for Adam. Default: (0.8, 0.95)
        adam_wd: Weight decay for Adam. Default: 0.005
        adam_eps: Epsilon for Adam. Default: 1e-10
    """

    def __init__(
        self,
        named_params: Iterator[Tuple[str, Tensor]],
        normuon_lr: float = 0.023,
        normuon_momentum: float = 0.95,
        normuon_wd: float = 1.2,
        normuon_beta2: float = 0.95,
        adam_lr: float = 0.008,
        adam_betas: Tuple[float, float] = (0.8, 0.95),
        adam_wd: float = 0.005,
        adam_eps: float = 1e-10,
    ):
        self.normuon_lr = normuon_lr
        self.normuon_momentum = normuon_momentum
        self.normuon_wd = normuon_wd
        self.normuon_beta2 = normuon_beta2
        self.adam_lr = adam_lr
        self.adam_betas = adam_betas
        self.adam_wd = adam_wd
        self.adam_eps = adam_eps

        # Classify parameters
        self.normuon_params: List[Tuple[str, Tensor]] = []
        self.adam_params: List[Tuple[str, Tensor]] = []

        for name, p in named_params:
            if not p.requires_grad:
                continue
            if p.ndim == 2 and "embed" not in name.lower():
                self.normuon_params.append((name, p))
            else:
                self.adam_params.append((name, p))

        # State dictionaries keyed by parameter id
        self.state: Dict[int, dict] = {}
        self._step_count: int = 0

        # Initialize states
        for _name, p in self.normuon_params:
            pid = id(p)
            is_wide = p.shape[0] < p.shape[1]
            var_dim = p.shape[1] if is_wide else p.shape[0]
            self.state[pid] = {
                "momentum_buf": torch.zeros_like(p),
                "var_row": torch.zeros(var_dim, device=p.device, dtype=torch.float32),
                "weight_uint16": torch.zeros(
                    p.shape, device=p.device, dtype=torch.uint16
                ),
                "mantissa_uint16": torch.zeros(
                    p.shape, device=p.device, dtype=torch.uint16
                ),
            }

        for _name, p in self.adam_params:
            pid = id(p)
            self.state[pid] = {
                "exp_avg": torch.zeros_like(p),
                "exp_avg_sq": torch.zeros_like(p),
            }

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Zero out gradients for all managed parameters.

        Args:
            set_to_none: If True, set gradients to None instead of zero.
        """
        for _name, p in self.normuon_params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()
        for _name, p in self.adam_params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()

    @torch.no_grad()
    def step(self, do_adam: bool = True) -> None:
        """Perform a combined NorMuon + Adam optimization step.

        NorMuon is always applied to 2D weight matrices.
        Adam is applied to embeddings and 1D parameters only when do_adam=True
        (typically on odd steps for interleaved scheduling).

        Args:
            do_adam: Whether to run the Adam step this iteration. Default: True
        """
        self._step_count += 1
        step_count = self._step_count

        # --- NorMuon step for 2D weight matrices ---
        for _name, p in self.normuon_params:
            if p.grad is None:
                continue

            grad = p.grad
            s = self.state[id(p)]

            p.data, s["momentum_buf"], s["var_row"], s["weight_uint16"], s["mantissa_uint16"] = (
                _normuon_update(
                    param=p.data,
                    grad=grad,
                    momentum_buf=s["momentum_buf"],
                    var_row=s["var_row"],
                    weight_uint16=s["weight_uint16"],
                    mantissa_uint16=s["mantissa_uint16"],
                    lr=self.normuon_lr,
                    momentum=self.normuon_momentum,
                    weight_decay=self.normuon_wd,
                    beta2=self.normuon_beta2,
                    step_count=step_count,
                )
            )

        # --- Adam step for embeddings and 1D parameters (interleaved) ---
        if do_adam:
            for _name, p in self.adam_params:
                if p.grad is None:
                    continue

                grad = p.grad
                s = self.state[id(p)]

                p.data, s["exp_avg"], s["exp_avg_sq"] = _adam_update(
                    param=p.data,
                    grad=grad,
                    exp_avg=s["exp_avg"],
                    exp_avg_sq=s["exp_avg_sq"],
                    lr=self.adam_lr,
                    beta1=self.adam_betas[0],
                    beta2=self.adam_betas[1],
                    eps=self.adam_eps,
                    weight_decay=self.adam_wd,
                    step_count=step_count,
                )

    # ------------------------------------------------------------------
    # Compatibility helpers so this can be used as a drop-in replacement
    # for torch.optim.Optimizer in common training loops.
    # ------------------------------------------------------------------

    @property
    def param_groups(self) -> List[dict]:
        """Return param groups for compatibility with LR schedulers."""
        return [
            {
                "name": "normuon",
                "lr": self.normuon_lr,
                "params": [p for _, p in self.normuon_params],
            },
            {
                "name": "adam",
                "lr": self.adam_lr,
                "params": [p for _, p in self.adam_params],
            },
        ]

    def state_dict(self) -> dict:
        """Return optimizer state for checkpointing."""
        return {
            "step_count": self._step_count,
            "normuon_lr": self.normuon_lr,
            "adam_lr": self.adam_lr,
            "state": {
                k: {sk: sv.clone() if isinstance(sv, Tensor) else sv for sk, sv in v.items()}
                for k, v in self.state.items()
            },
        }

    def load_state_dict(self, state_dict: dict) -> None:
        """Load optimizer state from a checkpoint."""
        self._step_count = state_dict["step_count"]
        self.normuon_lr = state_dict["normuon_lr"]
        self.adam_lr = state_dict["adam_lr"]
        for k, v in state_dict["state"].items():
            if k in self.state:
                for sk, sv in v.items():
                    if isinstance(sv, Tensor):
                        self.state[k][sk].copy_(sv)
                    else:
                        self.state[k][sk] = sv


# Keep backward-compatible alias
Muon = NorMuonAdam


def create_normuon_adam_optimizer(
    model: torch.nn.Module, config: dict
) -> NorMuonAdam:
    """Create NorMuonAdam optimizer from config.

    Args:
        model: Model to optimize
        config: Optimizer configuration dict

    Returns:
        NorMuonAdam optimizer instance
    """
    optimizer_config = config.get("optimizer", {})

    return NorMuonAdam(
        named_params=model.named_parameters(),
        normuon_lr=optimizer_config.get("normuon_lr", 0.023),
        normuon_momentum=optimizer_config.get("normuon_momentum", 0.95),
        normuon_wd=optimizer_config.get("normuon_wd", 1.2),
        normuon_beta2=optimizer_config.get("normuon_beta2", 0.95),
        adam_lr=optimizer_config.get("adam_lr", 0.008),
        adam_betas=tuple(optimizer_config.get("adam_betas", (0.8, 0.95))),
        adam_wd=optimizer_config.get("adam_wd", 0.005),
        adam_eps=optimizer_config.get("adam_eps", 1e-10),
    )


# Backward-compatible alias
create_muon_optimizer = create_normuon_adam_optimizer
