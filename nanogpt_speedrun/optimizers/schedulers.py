"""Learning rate schedulers.

Includes the legacy simple schedulers and the new staged LR scheduler
with warmup, cosine decay, linear cooldown, and momentum scheduling.
"""

import math
from typing import Callable, Optional


# ---------------------------------------------------------------------------
# Default per-parameter LR / WD multiplier table
# ---------------------------------------------------------------------------
# Keys are substring matches against fully-qualified parameter names.
# Order matters: first match wins.  The final ("",) entry is the fallback.
_DEFAULT_PARAM_MULTIPLIERS: list[tuple[tuple[str, ...], float, float]] = [
    # (name_substrings, lr_mul, wd_mul)
    (("embed",),               0.3,  0.0),   # token + position embeddings
    (("lm_head",),             0.3,  0.0),   # language-model head (tied or not)
    (("attn.qkv", "attn.c_attn"), 1.0, 1.0), # attention QKV projection
    (("attn.out", "attn.c_proj"), 0.7, 1.0),  # attention output projection
    (("mlp.fc", "mlp.c_fc"),   1.0,  1.0),   # MLP first linear
    (("mlp.proj", "mlp.c_proj"), 0.7, 1.0),  # MLP second linear
    (("ln", "norm", "scale", "bias"), 0.1, 0.0),  # layernorm / scalars
    (("",),                    1.0,  1.0),    # fallback
]


def _param_multipliers(
    param_name: str,
    table: Optional[list[tuple[tuple[str, ...], float, float]]] = None,
) -> tuple[float, float]:
    """Return (lr_mul, wd_mul) for a given parameter name.

    Args:
        param_name: Fully-qualified parameter name (e.g. "transformer.h.0.attn.qkv.weight").
        table: Override multiplier table.  Defaults to ``_DEFAULT_PARAM_MULTIPLIERS``.

    Returns:
        Tuple of (lr_multiplier, wd_multiplier).
    """
    if table is None:
        table = _DEFAULT_PARAM_MULTIPLIERS
    lowered = param_name.lower()
    for substrings, lr_m, wd_m in table:
        if any(s in lowered for s in substrings):
            return lr_m, wd_m
    return 1.0, 1.0


# ---------------------------------------------------------------------------
# Default stage definitions
# ---------------------------------------------------------------------------
_DEFAULT_STAGES: list[dict] = [
    {"start": 0,    "end": 497,  "lr_mul": 1.0},
    {"start": 497,  "end": 994,  "lr_mul": 1.52},
    {"start": 994,  "end": 1490, "lr_mul": 1.73},
    {"start": 1490, "end": 1530, "lr_mul": 1.0},   # extension / cooldown
]


def _stage_lr_mul(step: int, stages: list[dict]) -> float:
    """Return the stage-level LR multiplier for the current step.

    If *step* falls between two stages the earlier stage's multiplier is used.
    If *step* is past all stages the last stage's multiplier is returned.
    """
    for stage in stages:
        if stage["start"] <= step < stage["end"]:
            return stage["lr_mul"]
    # Past all stages -- return last stage multiplier
    return stages[-1]["lr_mul"]


# ---------------------------------------------------------------------------
# Core schedule curve helpers
# ---------------------------------------------------------------------------

def _warmup_cosine_cooldown(
    step: int,
    total_steps: int,
    warmup_steps: int,
    cooldown_frac: float,
) -> float:
    """Compute the base LR multiplier (0..1) for warmup + cosine + cooldown.

    1. Linear warmup from 0 to 1.0 over ``warmup_steps``.
    2. Cosine decay from 1.0 down through the middle portion.
    3. Linear cooldown over the last ``cooldown_frac`` fraction of total steps,
       decaying toward 0.

    The cosine segment and cooldown are blended so that the transition is
    continuous.  The cosine runs from the end of warmup to the end of training,
    and the cooldown linearly overrides during the final segment.
    """
    if step < 0:
        return 0.0

    # -- warmup --
    if step < warmup_steps:
        return (step + 1) / warmup_steps

    # -- cooldown region boundary --
    cooldown_start = int(total_steps * (1.0 - cooldown_frac))
    # Ensure cooldown_start is at least after warmup
    cooldown_start = max(cooldown_start, warmup_steps + 1)

    if step >= cooldown_start:
        # -- linear cooldown from the cosine value at cooldown_start toward 0 --
        cooldown_length = total_steps - cooldown_start
        if cooldown_length <= 0:
            return 0.0
        # cosine value at the start of cooldown (for continuity)
        cos_progress = (cooldown_start - warmup_steps) / max(total_steps - warmup_steps, 1)
        cos_progress = min(cos_progress, 1.0)
        cos_val_at_start = 0.5 * (1.0 + math.cos(math.pi * cos_progress))
        # linear ramp from cos_val_at_start -> 0
        t = (step - cooldown_start) / cooldown_length
        t = min(t, 1.0)
        return cos_val_at_start * (1.0 - t)

    # -- cosine decay between warmup and total_steps --
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    progress = min(progress, 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _momentum_schedule(
    step: int,
    total_steps: int,
    warmup_steps: int,
    momentum_range: tuple[float, float],
    cooldown_steps: int,
) -> float:
    """Compute momentum value for the current step.

    - Warmup: linearly ramp from momentum_range[0] to momentum_range[1]
      over the first ``warmup_steps``.
    - Constant at momentum_range[1] through training.
    - Cooldown: linearly decrease from momentum_range[1] to momentum_range[0]
      over the last ``cooldown_steps``.
    """
    mom_lo, mom_hi = momentum_range

    # Warmup
    if step < warmup_steps:
        t = step / max(warmup_steps, 1)
        return mom_lo + (mom_hi - mom_lo) * t

    # Cooldown
    cooldown_start = total_steps - cooldown_steps
    if step >= cooldown_start and cooldown_steps > 0:
        t = (step - cooldown_start) / cooldown_steps
        t = min(t, 1.0)
        return mom_hi - (mom_hi - mom_lo) * t

    # Constant
    return mom_hi


# ---------------------------------------------------------------------------
# Public API: staged scheduler
# ---------------------------------------------------------------------------

def get_staged_scheduler(
    optimizer,
    total_steps: int = 1530,
    warmup_steps: int = 75,
    cooldown_frac: float = 0.55,
    stages: Optional[list[dict]] = None,
    momentum_warmup_steps: int = 300,
    momentum_range: tuple[float, float] = (0.85, 0.95),
    momentum_cooldown_steps: int = 50,
    param_multiplier_table: Optional[list[tuple[tuple[str, ...], float, float]]] = None,
) -> Callable[[int], None]:
    """Create a staged learning-rate scheduler with momentum scheduling.

    The returned callable accepts a single ``step`` argument and mutates the
    optimizer's ``param_groups`` in-place (both ``lr`` and ``momentum`` /
    ``betas`` where applicable).

    Schedule components
    -------------------
    * **Stage LR multiplier** -- a piece-wise constant multiplier that changes
      between training stages (e.g. curriculum phases).
    * **Warmup + cosine decay + linear cooldown** -- the smooth base curve.
    * **Per-parameter multipliers** -- different parameter groups can receive
      different effective LR / WD scaling (e.g. smaller LR for embeddings).
    * **Momentum warmup / cooldown** -- momentum ramps up during early training
      and optionally decreases at the very end.

    Args:
        optimizer: Optimizer instance.  Each ``param_group`` should contain
            a ``'base_lr'`` key (set to the initial ``lr`` value) **or** the
            scheduler will snapshot ``lr`` on the first call.  Optionally,
            each group can carry a ``'name'`` key used for per-parameter
            multiplier matching.
        total_steps: Total number of training steps.
        warmup_steps: Number of linear-warmup steps.
        cooldown_frac: Fraction of total steps over which to linearly cool
            down the LR toward 0.
        stages: List of dicts ``{"start": int, "end": int, "lr_mul": float}``
            defining stage boundaries and their LR multipliers.
        momentum_warmup_steps: Steps over which momentum warms up.
        momentum_range: ``(low, high)`` momentum values.
        momentum_cooldown_steps: Steps at end of training over which momentum
            decreases back to the low value.
        param_multiplier_table: Optional override for the per-parameter
            multiplier table (see ``_DEFAULT_PARAM_MULTIPLIERS``).

    Returns:
        A callable ``scheduler(step: int) -> None`` that updates the
        optimizer's param groups for the given step.
    """
    if stages is None:
        stages = _DEFAULT_STAGES

    # Snapshot base learning rates on first access.  If the caller already
    # stored 'base_lr' in each group we respect that; otherwise we capture
    # whatever 'lr' is set to right now.
    _base_lrs_set = False

    def _ensure_base_lrs():
        nonlocal _base_lrs_set
        if _base_lrs_set:
            return
        for group in optimizer.param_groups:
            if "base_lr" not in group:
                group["base_lr"] = group["lr"]
            if "base_wd" not in group:
                group["base_wd"] = group.get("weight_decay", 0.0)
        _base_lrs_set = True

    def scheduler(step: int) -> None:
        """Update optimizer LR and momentum for the given training step."""
        _ensure_base_lrs()

        # 1. Base curve (warmup + cosine + cooldown)
        base_mul = _warmup_cosine_cooldown(
            step, total_steps, warmup_steps, cooldown_frac,
        )

        # 2. Stage multiplier
        stage_mul = _stage_lr_mul(step, stages)

        # 3. Momentum
        mom = _momentum_schedule(
            step, total_steps, momentum_warmup_steps,
            momentum_range, momentum_cooldown_steps,
        )

        # 4. Apply to each param group
        for group in optimizer.param_groups:
            base_lr = group["base_lr"]
            base_wd = group["base_wd"]
            group_name = group.get("name", "")

            # Per-parameter multipliers
            p_lr_mul, p_wd_mul = _param_multipliers(
                group_name, param_multiplier_table,
            )

            # Effective LR = base_lr * base_curve * stage_mul * param_mul
            group["lr"] = base_lr * base_mul * stage_mul * p_lr_mul

            # Effective WD = base_wd * param_wd_mul  (WD not scaled by LR curve)
            group["weight_decay"] = base_wd * p_wd_mul

            # Momentum -- works for both SGD-style ('momentum') and Adam-style ('betas')
            if "momentum" in group:
                group["momentum"] = mom
            if "betas" in group:
                # Only adjust beta1; leave beta2 alone
                _, beta2 = group["betas"]
                group["betas"] = (mom, beta2)

    return scheduler


# ---------------------------------------------------------------------------
# Legacy schedulers (kept for backward compatibility)
# ---------------------------------------------------------------------------

def get_lr_scheduler(
    optimizer,
    warmup_steps: int,
    max_steps: int,
    lr_schedule: str = 'cosine',
    min_lr_ratio: float = 0.1,
) -> Callable[[int], None]:
    """Create learning rate scheduler (legacy).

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
    """Cosine learning rate schedule with linear warmup (legacy).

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
