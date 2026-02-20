"""Evaluation script for trained models."""

import sys
import os
import argparse
from pathlib import Path
import torch
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from nanogpt_speedrun.models import GPT, GPTConfig
from nanogpt_speedrun.data import create_fineweb_dataloader
from nanogpt_speedrun.utils import load_config


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Evaluate trained GPT model')

    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to checkpoint file',
    )
    parser.add_argument(
        '--data_path',
        type=str,
        default='data/fineweb_10B',
        help='Path to FineWeb data directory',
    )
    parser.add_argument(
        '--split',
        type=str,
        default='val',
        choices=['train', 'val'],
        help='Dataset split to evaluate on',
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=8,
        help='Batch size for evaluation',
    )
    parser.add_argument(
        '--max_batches',
        type=int,
        default=None,
        help='Maximum number of batches to evaluate (default: all)',
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to use',
    )

    return parser.parse_args()


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: str,
    max_batches: int = None,
) -> dict:
    """Evaluate model on dataset.

    Args:
        model: Model to evaluate
        dataloader: Data loader
        device: Device to use
        max_batches: Maximum number of batches

    Returns:
        dict with evaluation metrics
    """
    model.eval()

    total_loss = 0.0
    total_tokens = 0
    num_batches = 0

    for batch in tqdm(dataloader, desc="Evaluating"):
        input_ids = batch['input_ids'].to(device)
        labels = batch['labels'].to(device)

        # Forward pass
        _, loss = model(input_ids, labels)

        total_loss += loss.item() * input_ids.numel()
        total_tokens += input_ids.numel()
        num_batches += 1

        if max_batches is not None and num_batches >= max_batches:
            break

    # Compute metrics
    avg_loss = total_loss / total_tokens
    perplexity = torch.exp(torch.tensor(avg_loss)).item()

    return {
        'loss': avg_loss,
        'perplexity': perplexity,
        'num_batches': num_batches,
        'total_tokens': total_tokens,
    }


def main():
    """Main evaluation function."""
    args = parse_args()

    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location='cpu')

    # Create model
    print("Creating model...")
    config = checkpoint['config']
    model_config = GPTConfig.from_dict(config.get('model', {}))
    model = GPT(model_config)

    # Load weights
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint)

    model = model.to(args.device)
    model.eval()

    print(f"Model parameters: {model.get_num_params():,}")
    print(f"Checkpoint step: {checkpoint.get('step', 'unknown')}")

    # Create dataloader
    print(f"\nLoading {args.split} data from {args.data_path}...")
    dataloader = create_fineweb_dataloader(
        data_path=args.data_path,
        block_size=model_config.block_size,
        batch_size=args.batch_size,
        split=args.split,
        num_workers=4,
        pin_memory=True,
        distributed=False,
    )

    # Evaluate
    print(f"\nEvaluating on {args.split} set...")
    metrics = evaluate_model(
        model=model,
        dataloader=dataloader,
        device=args.device,
        max_batches=args.max_batches,
    )

    # Print results
    print("\n" + "="*50)
    print("Evaluation Results")
    print("="*50)
    print(f"Loss: {metrics['loss']:.6f}")
    print(f"Perplexity: {metrics['perplexity']:.2f}")
    print(f"Tokens evaluated: {metrics['total_tokens']:,}")
    print(f"Batches: {metrics['num_batches']}")
    print("="*50 + "\n")

    # Check if target reached
    if metrics['loss'] <= 3.28:
        print("✓ Target validation loss (≤3.28) achieved!")
    else:
        print(f"✗ Target validation loss not reached (current: {metrics['loss']:.4f}, target: ≤3.28)")


if __name__ == '__main__':
    main()
