"""Distributed training utilities."""

import os
import torch
import torch.distributed as dist
from typing import Dict


def setup_distributed(num_gpus: int) -> Dict[str, any]:
    """Setup distributed training based on GPU count.

    Args:
        num_gpus: Number of GPUs to use

    Returns:
        dict with distributed configuration:
            - is_distributed: Whether distributed training is enabled
            - rank: Current process rank
            - world_size: Total number of processes
            - local_rank: Local rank within node
            - device: Device to use
    """
    if num_gpus <= 1:
        # Single GPU mode
        return {
            'is_distributed': False,
            'rank': 0,
            'world_size': 1,
            'local_rank': 0,
            'device': torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'),
        }

    # Multi-GPU mode: check if already initialized (torchrun)
    if dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
    else:
        # Initialize process group
        # torchrun sets these environment variables
        rank = int(os.environ.get('RANK', 0))
        world_size = int(os.environ.get('WORLD_SIZE', num_gpus))
        local_rank = int(os.environ.get('LOCAL_RANK', 0))

        # Initialize
        dist.init_process_group(
            backend='nccl',
            init_method='env://',
            world_size=world_size,
            rank=rank,
        )

    # Set device
    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')

    # Print info on rank 0
    if rank == 0:
        print(f"Distributed training initialized:")
        print(f"  World size: {world_size}")
        print(f"  Backend: nccl")

    return {
        'is_distributed': True,
        'rank': rank,
        'world_size': world_size,
        'local_rank': local_rank,
        'device': device,
    }


def cleanup_distributed():
    """Cleanup distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int = None) -> bool:
    """Check if current process is main process.

    Args:
        rank: Process rank (if None, check environment)

    Returns:
        True if main process (rank 0)
    """
    if rank is not None:
        return rank == 0

    if dist.is_initialized():
        return dist.get_rank() == 0

    return True


def barrier():
    """Synchronize all processes."""
    if dist.is_initialized():
        dist.barrier()


def all_reduce(tensor: torch.Tensor, op=dist.ReduceOp.SUM) -> torch.Tensor:
    """All-reduce tensor across processes.

    Args:
        tensor: Tensor to reduce
        op: Reduction operation

    Returns:
        Reduced tensor
    """
    if dist.is_initialized():
        dist.all_reduce(tensor, op=op)
    return tensor


def gather_tensor(tensor: torch.Tensor, dst: int = 0) -> list[torch.Tensor]:
    """Gather tensor from all processes to destination rank.

    Args:
        tensor: Tensor to gather
        dst: Destination rank

    Returns:
        List of tensors (only valid on dst rank)
    """
    if not dist.is_initialized():
        return [tensor]

    world_size = dist.get_world_size()
    rank = dist.get_rank()

    # Prepare output list on dst rank
    if rank == dst:
        tensor_list = [torch.zeros_like(tensor) for _ in range(world_size)]
    else:
        tensor_list = None

    # Gather
    dist.gather(tensor, gather_list=tensor_list, dst=dst)

    return tensor_list if rank == dst else []
