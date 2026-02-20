"""Main training script with CLI-based GPU configuration."""

import sys
import os
import argparse
from pathlib import Path
import torch

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from nanogpt_speedrun.models import GPT, GPTConfig
from nanogpt_speedrun.optimizers import Muon, get_lr_scheduler
from nanogpt_speedrun.data import create_fineweb_dataloader
from nanogpt_speedrun.training import Trainer, setup_distributed, cleanup_distributed
from nanogpt_speedrun.utils import (
    load_config,
    merge_configs,
    save_config,
    detect_gpus,
    setup_device,
    create_output_dir,
    print_gpu_info,
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train NanoGPT with speedrun optimizations')

    # Configuration files
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to model config YAML',
    )
    parser.add_argument(
        '--optimizer_config',
        type=str,
        default='configs/optimizer_muon.yaml',
        help='Path to optimizer config YAML',
    )
    parser.add_argument(
        '--training_config',
        type=str,
        default='configs/training_schedule.yaml',
        help='Path to training schedule config YAML',
    )

    # GPU configuration
    parser.add_argument(
        '--num_gpus',
        type=int,
        default=None,
        help='Number of GPUs to use (auto-detect if not specified)',
    )

    # Data (downloaded from modded-nanogpt: https://github.com/KellerJordan/modded-nanogpt)
    parser.add_argument(
        '--data_path',
        type=str,
        default='data/fineweb10B',
        help='Path to FineWeb data directory (default: data/fineweb10B)',
    )

    # Training
    parser.add_argument(
        '--resume_from',
        type=str,
        default=None,
        help='Checkpoint to resume from',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed',
    )

    # Output
    parser.add_argument(
        '--output_dir',
        type=str,
        default=None,
        help='Output directory (auto-generated if not specified)',
    )

    return parser.parse_args()


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)


def main():
    """Main training function."""
    args = parse_args()

    # Set seed
    set_seed(args.seed)

    # Print GPU info
    print_gpu_info()

    # Load configurations
    print("Loading configurations...")
    model_config = load_config(args.config)
    optimizer_config = load_config(args.optimizer_config)
    training_config = load_config(args.training_config)

    # Merge configs
    config = merge_configs(model_config, optimizer_config, training_config)

    # Setup device and distributed
    if args.num_gpus is None:
        available_gpus = detect_gpus()
        if available_gpus > 1:
            print(f"\nDetected {available_gpus} GPUs.")
            print("Specify --num_gpus to use a different number.")
        args.num_gpus = available_gpus

    dist_config = setup_distributed(args.num_gpus)
    is_main_process = (dist_config['rank'] == 0)

    # Create output directory (only on main process)
    if is_main_process:
        if args.output_dir is None:
            output_dir = create_output_dir(config, args.num_gpus)
        else:
            output_dir = Path(args.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

        # Save merged config
        save_config(config, output_dir / 'config.yaml')
        print(f"\nSaved configuration to {output_dir / 'config.yaml'}")
    else:
        output_dir = None

    # Broadcast output_dir to all processes
    if dist_config['is_distributed']:
        if is_main_process:
            output_dir_str = str(output_dir)
        else:
            output_dir_str = None

        # Simple broadcast using object list
        output_dir_list = [output_dir_str] if is_main_process else [None]
        torch.distributed.broadcast_object_list(output_dir_list, src=0)
        output_dir = Path(output_dir_list[0])

    # Create model
    print("\nCreating model...")
    gpt_config = GPTConfig.from_dict(config.get('model', {}))
    model = GPT(gpt_config)

    if is_main_process:
        print(f"Model parameters: {model.get_num_params():,}")

    # Create optimizer
    print("Creating optimizer...")
    optimizer = Muon(
        model.parameters(),
        lr=config.get('optimizer', {}).get('lr', 0.023),
        momentum=config.get('optimizer', {}).get('momentum', 0.95),
        weight_decay=config.get('optimizer', {}).get('weight_decay', 0.01),
        ortho_method=config.get('optimizer', {}).get('ortho_method', 'newton_schulz'),
        ortho_iterations=config.get('optimizer', {}).get('ortho_iterations', 5),
    )

    # Create learning rate scheduler
    lr_scheduler = get_lr_scheduler(
        optimizer=optimizer,
        warmup_steps=config.get('optimizer', {}).get('warmup_steps', 100),
        max_steps=config.get('training', {}).get('total_steps', 4050),
        lr_schedule=config.get('optimizer', {}).get('lr_schedule', 'cosine'),
        min_lr_ratio=config.get('optimizer', {}).get('min_lr_ratio', 0.1),
    )

    # Create dataloaders
    print("Creating dataloaders...")
    training_config_dict = config.get('training', {})
    data_config = config.get('data', {})

    # Get batch size from first stage
    stages = training_config_dict.get('stages', [])
    if stages:
        batch_size = stages[0].get('batch_size', 8)
    else:
        batch_size = 8

    train_loader = create_fineweb_dataloader(
        data_path=args.data_path,
        block_size=gpt_config.block_size,
        batch_size=batch_size,
        split='train',
        num_workers=data_config.get('num_workers', 4),
        pin_memory=data_config.get('pin_memory', True),
        prefetch_factor=data_config.get('prefetch_factor', 2),
        distributed=dist_config['is_distributed'],
        world_size=dist_config['world_size'],
        rank=dist_config['rank'],
        seed=args.seed,
    )

    val_loader = create_fineweb_dataloader(
        data_path=args.data_path,
        block_size=gpt_config.block_size,
        batch_size=batch_size,
        split='val',
        num_workers=data_config.get('num_workers', 4),
        pin_memory=data_config.get('pin_memory', True),
        prefetch_factor=data_config.get('prefetch_factor', 2),
        distributed=dist_config['is_distributed'],
        world_size=dist_config['world_size'],
        rank=dist_config['rank'],
        seed=args.seed,
    )

    # Create trainer
    print("Creating trainer...")
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        dist_config=dist_config,
        output_dir=output_dir,
        lr_scheduler=lr_scheduler,
    )

    # Compile model if requested
    if config.get('training', {}).get('compile_model', False) and is_main_process:
        print("Compiling model with torch.compile...")
        try:
            model = torch.compile(model)
            print("Model compiled successfully")
        except Exception as e:
            print(f"Warning: Failed to compile model: {e}")

    # Train
    print("\n" + "="*50)
    print("Starting training")
    print("="*50 + "\n")

    try:
        trainer.train(resume_from=args.resume_from)
    finally:
        # Cleanup
        cleanup_distributed()

    if is_main_process:
        print("\n" + "="*50)
        print("Training complete!")
        print(f"Checkpoints saved to: {output_dir / 'checkpoints'}")
        print(f"Logs saved to: {output_dir / 'logs'}")
        print("="*50 + "\n")


if __name__ == '__main__':
    main()
