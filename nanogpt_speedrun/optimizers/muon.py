"""Muon optimizer with Newton-Schulz orthogonalization.

Based on: https://github.com/KellerJordan/modded-nanogpt
"""

import torch
from torch.optim import Optimizer
from typing import List, Optional


class Muon(Optimizer):
    """Muon optimizer with momentum and Newton-Schulz orthogonalization.

    Algorithm:
        1. Momentum update: m_t = β*m_{t-1} + g_t
        2. Orthogonalize (for 2D params): M ← NewtonSchulz(m_t)
        3. Parameter update: θ_t = θ_{t-1} - lr*m_t - wd*θ_{t-1}

    Args:
        params: Iterable of parameters to optimize
        lr: Learning rate
        momentum: Momentum factor (default: 0.95)
        weight_decay: Weight decay coefficient (default: 0.01)
        ortho_method: Orthogonalization method ('newton_schulz')
        ortho_iterations: Number of Newton-Schulz iterations (default: 5)
    """

    def __init__(
        self,
        params,
        lr: float = 0.023,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        ortho_method: str = 'newton_schulz',
        ortho_iterations: int = 5,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0 or momentum >= 1.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            ortho_method=ortho_method,
            ortho_iterations=ortho_iterations,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """Perform a single optimization step.

        Args:
            closure: A closure that reevaluates the model and returns the loss

        Returns:
            Loss if closure is provided, else None
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            weight_decay = group['weight_decay']
            ortho_method = group['ortho_method']
            ortho_iterations = group['ortho_iterations']

            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad

                # Initialize momentum buffer
                state = self.state[p]
                if len(state) == 0:
                    state['momentum_buffer'] = torch.zeros_like(p)

                buf = state['momentum_buffer']

                # Momentum update: m_t = β*m_{t-1} + g_t
                buf.mul_(momentum).add_(grad)

                # Orthogonalize momentum for 2D parameters (weight matrices)
                if len(p.shape) == 2:
                    if ortho_method == 'newton_schulz':
                        self._newton_schulz_orthogonalize(buf, ortho_iterations)
                    else:
                        raise ValueError(f"Unknown orthogonalization method: {ortho_method}")

                # Parameter update with decoupled weight decay
                # θ_t = θ_{t-1} - lr*m_t - wd*θ_{t-1}
                p.mul_(1 - lr * weight_decay)  # Weight decay
                p.add_(buf, alpha=-lr)  # Momentum update

        return loss

    @staticmethod
    def _newton_schulz_orthogonalize(matrix: torch.Tensor, iterations: int = 5):
        """Apply Newton-Schulz orthogonalization in-place.

        Iteratively applies: M ← 1.5M - 0.5M(M^T M)

        This converges to the orthogonal matrix closest to the input.

        Args:
            matrix: 2D tensor to orthogonalize (modified in-place)
            iterations: Number of iterations (default: 5)
        """
        # Normalize to help convergence
        norm = matrix.norm()
        matrix.div_(norm + 1e-7)

        # Newton-Schulz iterations
        for _ in range(iterations):
            # Compute M^T M
            mat_t_mat = matrix.t() @ matrix

            # Update: M ← 1.5M - 0.5M(M^T M)
            matrix.mul_(1.5)
            matrix.sub_(matrix @ mat_t_mat, alpha=0.5)

        # Restore norm
        matrix.mul_(norm)

    def get_ortho_error(self) -> float:
        """Compute orthogonality error for debugging.

        Returns average ||M^T M - I||_F for all 2D parameters.

        Returns:
            Average Frobenius norm of orthogonality error
        """
        errors = []
        for group in self.param_groups:
            for p in group['params']:
                if len(p.shape) == 2:
                    state = self.state[p]
                    if 'momentum_buffer' in state:
                        buf = state['momentum_buffer']
                        # Normalize
                        M = buf / (buf.norm() + 1e-7)
                        # Compute M^T M - I
                        identity = torch.eye(M.shape[1], device=M.device, dtype=M.dtype)
                        if M.shape[0] >= M.shape[1]:
                            # Tall matrix: check M^T M ≈ I
                            error = torch.norm(M.t() @ M - identity)
                        else:
                            # Wide matrix: check M M^T ≈ I
                            identity = torch.eye(M.shape[0], device=M.device, dtype=M.dtype)
                            error = torch.norm(M @ M.t() - identity)
                        errors.append(error.item())

        return sum(errors) / len(errors) if errors else 0.0


def create_muon_optimizer(model: torch.nn.Module, config: dict) -> Muon:
    """Create Muon optimizer from config.

    Args:
        model: Model to optimize
        config: Optimizer configuration dict

    Returns:
        Muon optimizer instance
    """
    optimizer_config = config.get('optimizer', {})

    return Muon(
        model.parameters(),
        lr=optimizer_config.get('lr', 0.023),
        momentum=optimizer_config.get('momentum', 0.95),
        weight_decay=optimizer_config.get('weight_decay', 0.01),
        ortho_method=optimizer_config.get('ortho_method', 'newton_schulz'),
        ortho_iterations=optimizer_config.get('ortho_iterations', 5),
    )
