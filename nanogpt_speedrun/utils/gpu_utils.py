"""GPU detection and setup utilities."""

import os
from pathlib import Path
import torch


def detect_gpus():
    """Detect available GPUs and return count.

    Returns:
        int: Number of available GPUs (0 if CPU only)
    """
    if torch.cuda.is_available():
        return torch.cuda.device_count()
    return 0


def setup_device(num_gpus=None):
    """Setup device based on GPU count.

    Args:
        num_gpus: Number of GPUs to use (None for auto-detect)

    Returns:
        tuple: (device, is_distributed)
            - device: torch.device to use
            - is_distributed: Whether distributed training should be used
    """
    available_gpus = detect_gpus()

    if num_gpus is None:
        # Auto-detect mode
        num_gpus = available_gpus
        if num_gpus > 1:
            print(f"Detected {num_gpus} GPUs. Use --num_gpus to specify count.")

    if num_gpus == 0:
        print("No GPUs detected. Using CPU.")
        return torch.device('cpu'), False
    elif num_gpus == 1:
        print(f"Using single GPU: {torch.cuda.get_device_name(0)}")
        return torch.device('cuda:0'), False
    else:
        # Multi-GPU: will use DDP
        print(f"Using {num_gpus} GPUs for distributed training")
        return torch.device('cuda'), True


def create_output_dir(config, num_gpus):
    """Create output directory based on GPU count.

    Directory structure:
        experiments/single_gpu/{model}_{optimizer}_runN/
        experiments/multi_gpu/{model}_{optimizer}_{N}gpu_runN/

    Args:
        config: Configuration dictionary with model and optimizer info
        num_gpus: Number of GPUs being used

    Returns:
        Path: Output directory path
    """
    base_dir = Path('experiments')

    if num_gpus <= 1:
        gpu_dir = base_dir / 'single_gpu'
    else:
        gpu_dir = base_dir / 'multi_gpu'

    # Create experiment name: model_optimizer_numgpu_runN
    model_name = config.get('model', {}).get('name', 'gpt')
    optimizer_type = config.get('optimizer', {}).get('type', 'muon')

    exp_name = f"{model_name}_{optimizer_type}"
    if num_gpus > 1:
        exp_name += f"_{num_gpus}gpu"

    # Find next run number
    existing = list(gpu_dir.glob(f"{exp_name}_run*"))
    run_num = len(existing) + 1
    exp_name += f"_run{run_num}"

    output_dir = gpu_dir / exp_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create subdirectories
    (output_dir / 'checkpoints').mkdir(exist_ok=True)
    (output_dir / 'logs').mkdir(exist_ok=True)

    print(f"Output directory: {output_dir}")
    return output_dir


def print_gpu_info():
    """Print GPU information for logging."""
    if not torch.cuda.is_available():
        print("GPU: None (CPU only)")
        return

    num_gpus = torch.cuda.device_count()
    print(f"\nGPU Information:")
    print(f"  Available GPUs: {num_gpus}")

    for i in range(num_gpus):
        name = torch.cuda.get_device_name(i)
        props = torch.cuda.get_device_properties(i)
        memory_gb = props.total_memory / 1e9
        print(f"  GPU {i}: {name}")
        print(f"    Memory: {memory_gb:.2f} GB")
        print(f"    Compute Capability: {props.major}.{props.minor}")

    print()


def get_device_properties():
    """Get device properties for current GPU.

    Returns:
        dict: Device properties or None if no GPU
    """
    if not torch.cuda.is_available():
        return None

    props = torch.cuda.get_device_properties(0)
    return {
        'name': torch.cuda.get_device_name(0),
        'total_memory_gb': props.total_memory / 1e9,
        'compute_capability': f"{props.major}.{props.minor}",
        'multi_processor_count': props.multi_processor_count,
    }
