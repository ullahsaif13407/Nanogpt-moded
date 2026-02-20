"""Checkpoint management utilities."""

import torch
from pathlib import Path
from typing import Dict, Any, Optional
import glob


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: Dict[str, Any],
    checkpoint_dir: str,
    is_best: bool = False,
    keep_last_n: int = 3,
):
    """Save training checkpoint.

    Args:
        model: Model to save
        optimizer: Optimizer to save
        step: Current training step
        config: Configuration dictionary
        checkpoint_dir: Directory to save checkpoints
        is_best: Whether this is the best checkpoint
        keep_last_n: Number of recent checkpoints to keep
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Get model state dict (unwrap DDP if needed)
    if hasattr(model, 'module'):
        model_state = model.module.state_dict()
    else:
        model_state = model.state_dict()

    # Create checkpoint
    checkpoint = {
        'step': step,
        'model': model_state,
        'optimizer': optimizer.state_dict(),
        'config': config,
    }

    # Save regular checkpoint
    checkpoint_path = checkpoint_dir / f'checkpoint_{step}.pt'
    torch.save(checkpoint, checkpoint_path)
    print(f"Saved checkpoint to {checkpoint_path}")

    # Save best checkpoint
    if is_best:
        best_path = checkpoint_dir / 'best_checkpoint.pt'
        torch.save(checkpoint, best_path)
        print(f"Saved best checkpoint to {best_path}")

    # Clean up old checkpoints
    if keep_last_n > 0:
        _cleanup_old_checkpoints(checkpoint_dir, keep_last_n)


def load_checkpoint(
    checkpoint_path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = 'cpu',
) -> Dict[str, Any]:
    """Load checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file
        model: Model to load weights into
        optimizer: Optional optimizer to load state into
        device: Device to load checkpoint to

    Returns:
        Checkpoint dictionary with metadata
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Load model state
    if hasattr(model, 'module'):
        model.module.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint['model'])

    # Load optimizer state
    if optimizer is not None and 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])

    print(f"Loaded checkpoint from step {checkpoint['step']}")
    return checkpoint


def get_latest_checkpoint(checkpoint_dir: str) -> Optional[str]:
    """Get path to latest checkpoint.

    Args:
        checkpoint_dir: Directory containing checkpoints

    Returns:
        Path to latest checkpoint, or None if no checkpoints found
    """
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.exists():
        return None

    # Find all checkpoint files
    checkpoints = glob.glob(str(checkpoint_dir / 'checkpoint_*.pt'))

    if not checkpoints:
        return None

    # Sort by step number
    checkpoints.sort(key=lambda x: int(Path(x).stem.split('_')[-1]))

    return checkpoints[-1]


def _cleanup_old_checkpoints(checkpoint_dir: Path, keep_last_n: int):
    """Remove old checkpoints, keeping only the last N.

    Args:
        checkpoint_dir: Directory containing checkpoints
        keep_last_n: Number of recent checkpoints to keep
    """
    # Find all checkpoint files (excluding best_checkpoint.pt)
    checkpoints = glob.glob(str(checkpoint_dir / 'checkpoint_*.pt'))
    checkpoints = [p for p in checkpoints if 'best' not in p]

    if len(checkpoints) <= keep_last_n:
        return

    # Sort by step number
    checkpoints.sort(key=lambda x: int(Path(x).stem.split('_')[-1]))

    # Remove old checkpoints
    for checkpoint_path in checkpoints[:-keep_last_n]:
        Path(checkpoint_path).unlink()
        print(f"Removed old checkpoint: {checkpoint_path}")
