"""Learning rate schedulers."""

import math
from typing import Callable


def get_lr_scheduler(
    optimizer,
    warmup_steps: int,
    max_steps: int,
    lr_schedule: str = 'cosine',
    min_lr_ratio: float = 0.1,
) -> Callable[[int], None]:
    """Create learning rate scheduler.

    Args:
        optimizer: Optimizer instance
        warmup_steps: Number of warmup steps
        max_steps: Total number of training steps
        lr_schedule: Schedule type ('cosine', 'linear', 'constant')
        min_lr_ratio: Minimum learning rate as ratio of base LR

    Returns:
        Function that takes step and updates LR
    """
    # Get base learning rates from optimizer
    base_lrs = [group['lr'] for group in optimizer.param_groups]

    def scheduler(step: int):
        """Update learning rate based on step.

        Args:
            step: Current training step
        """
        # Warmup phase
        if step < warmup_steps:
            lr_multiplier = (step + 1) / warmup_steps
        else:
            # After warmup
            progress = (step - warmup_steps) / (max_steps - warmup_steps)
            progress = min(progress, 1.0)

            if lr_schedule == 'cosine':
                # Cosine annealing
                lr_multiplier = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (
                    1.0 + math.cos(math.pi * progress)
                )
            elif lr_schedule == 'linear':
                # Linear decay
                lr_multiplier = 1.0 - (1.0 - min_lr_ratio) * progress
            elif lr_schedule == 'constant':
                # Constant after warmup
                lr_multiplier = 1.0
            else:
                raise ValueError(f"Unknown lr_schedule: {lr_schedule}")

        # Update all parameter groups
        for param_group, base_lr in zip(optimizer.param_groups, base_lrs):
            param_group['lr'] = base_lr * lr_multiplier

    return scheduler


def get_cosine_schedule_with_warmup(
    optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.1,
) -> Callable[[int], None]:
    """Cosine learning rate schedule with linear warmup.

    Args:
        optimizer: Optimizer instance
        warmup_steps: Number of warmup steps
        total_steps: Total number of training steps
        min_lr_ratio: Minimum LR as ratio of base LR

    Returns:
        Scheduler function
    """
    return get_lr_scheduler(
        optimizer=optimizer,
        warmup_steps=warmup_steps,
        max_steps=total_steps,
        lr_schedule='cosine',
        min_lr_ratio=min_lr_ratio,
    )
