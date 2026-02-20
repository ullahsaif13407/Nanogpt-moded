"""Logging utilities for training."""

import os
from pathlib import Path
from typing import Optional, Dict, Any
import json


class Logger:
    """Simple logger for training metrics.

    Args:
        log_dir: Directory to save logs
        use_wandb: Whether to use Weights & Biases
        project_name: W&B project name
        run_name: W&B run name
        config: Configuration dictionary
    """

    def __init__(
        self,
        log_dir: str,
        use_wandb: bool = False,
        project_name: str = "nanogpt_speedrun",
        run_name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.use_wandb = use_wandb
        self.wandb_run = None

        # Initialize wandb if requested
        if use_wandb:
            try:
                import wandb
                self.wandb_run = wandb.init(
                    project=project_name,
                    name=run_name,
                    config=config,
                )
                print(f"Initialized Weights & Biases: {project_name}/{run_name}")
            except ImportError:
                print("Warning: wandb not installed, logging locally only")
                self.use_wandb = False

        # Create local log file
        self.log_file = self.log_dir / 'metrics.jsonl'

    def log(self, metrics: Dict[str, Any], step: int):
        """Log metrics.

        Args:
            metrics: Dictionary of metrics to log
            step: Training step
        """
        # Add step to metrics
        metrics = {'step': step, **metrics}

        # Log to wandb
        if self.use_wandb and self.wandb_run is not None:
            self.wandb_run.log(metrics, step=step)

        # Log to local file (JSONL format)
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(metrics) + '\n')

    def log_config(self, config: Dict[str, Any]):
        """Log configuration.

        Args:
            config: Configuration dictionary
        """
        config_file = self.log_dir / 'config.json'
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)

    def finish(self):
        """Finish logging."""
        if self.use_wandb and self.wandb_run is not None:
            self.wandb_run.finish()


def load_metrics(log_dir: str) -> list[Dict[str, Any]]:
    """Load metrics from log file.

    Args:
        log_dir: Directory containing logs

    Returns:
        List of metric dictionaries
    """
    log_file = Path(log_dir) / 'metrics.jsonl'

    if not log_file.exists():
        return []

    metrics = []
    with open(log_file, 'r') as f:
        for line in f:
            metrics.append(json.loads(line))

    return metrics


def print_metrics(metrics: Dict[str, Any], prefix: str = ""):
    """Pretty print metrics.

    Args:
        metrics: Dictionary of metrics
        prefix: Prefix string for each line
    """
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{prefix}{key}: {value:.6f}")
        else:
            print(f"{prefix}{key}: {value}")
