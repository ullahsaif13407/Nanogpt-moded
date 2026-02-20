"""FineWeb dataset loading for pre-tokenized modded-nanogpt format.

Loads pre-tokenized data from:
    https://huggingface.co/datasets/kjj0/fineweb10B-gpt2

Data is stored as memory-mapped binary files of uint16 tokens.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from pathlib import Path
from typing import Dict, Optional, Any


class FineWebDataset(Dataset):
    """Memory-mapped dataset for pre-tokenized FineWeb data.

    Reads binary files of uint16 tokens and produces fixed-length
    sequences for language model training. Supports variable sequence
    lengths for curriculum scheduling.

    Args:
        data_path: Path to directory containing .bin shard files
        block_size: Sequence length (number of tokens per sample)
        split: Data split ('train' or 'val')
    """

    def __init__(self, data_path: str, block_size: int, split: str = 'train'):
        super().__init__()
        self.block_size = block_size
        self.split = split
        self.data_path = Path(data_path)

        # Find all shard files for this split
        pattern = f"fineweb_{split}_*.bin"
        self.shard_files = sorted(self.data_path.glob(pattern))

        if not self.shard_files:
            # Fall back to .npy format
            npy_path = self.data_path / f"{split}.npy"
            if npy_path.exists():
                self._data = np.memmap(str(npy_path), dtype=np.uint16, mode='r')
                self._num_tokens = len(self._data)
                self._use_shards = False
            else:
                raise FileNotFoundError(
                    f"No data files found at {self.data_path} for split '{split}'. "
                    f"Expected {pattern} or {split}.npy"
                )
        else:
            self._use_shards = True
            # Load first shard to determine tokens-per-shard
            self._shard_token_counts = []
            self._num_tokens = 0
            for shard_path in self.shard_files:
                num_tokens = os.path.getsize(shard_path) // 2  # uint16 = 2 bytes
                self._shard_token_counts.append(num_tokens)
                self._num_tokens += num_tokens

            # Precompute cumulative offsets for fast indexing
            self._cumulative_tokens = np.cumsum([0] + self._shard_token_counts)

            # Lazy-load shards as memory-mapped arrays
            self._shards = [None] * len(self.shard_files)

    @property
    def num_tokens(self) -> int:
        """Total number of tokens in the dataset."""
        return self._num_tokens

    def _get_shard(self, shard_idx: int) -> np.ndarray:
        """Lazy-load a shard as a memory-mapped array.

        Args:
            shard_idx: Index of the shard to load

        Returns:
            Memory-mapped numpy array of uint16 tokens
        """
        if self._shards[shard_idx] is None:
            self._shards[shard_idx] = np.memmap(
                str(self.shard_files[shard_idx]),
                dtype=np.uint16,
                mode='r',
            )
        return self._shards[shard_idx]

    def __len__(self) -> int:
        """Number of complete sequences in the dataset."""
        # +1 because we need block_size tokens for input and the next token for label
        return max(0, (self._num_tokens - 1) // self.block_size)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single training sample.

        Returns input_ids and labels where labels are input_ids shifted by 1.

        Args:
            idx: Sample index

        Returns:
            Dictionary with 'input_ids' and 'labels' tensors of shape (block_size,)
        """
        start = idx * self.block_size
        end = start + self.block_size + 1  # +1 for the label shift

        if not self._use_shards:
            # Simple single-file mode
            tokens = self._data[start:end].astype(np.int64)
        else:
            # Multi-shard mode: find which shard(s) contain this range
            tokens = self._read_token_range(start, end)

        buf = torch.from_numpy(tokens.copy())
        input_ids = buf[:-1]
        labels = buf[1:]

        return {'input_ids': input_ids, 'labels': labels}

    def _read_token_range(self, start: int, end: int) -> np.ndarray:
        """Read a range of tokens across shards.

        Args:
            start: Start token index (inclusive)
            end: End token index (exclusive)

        Returns:
            Numpy array of tokens as int64
        """
        # Find starting shard
        shard_idx = np.searchsorted(self._cumulative_tokens[1:], start, side='right')
        result = []
        pos = start

        while pos < end and shard_idx < len(self.shard_files):
            shard = self._get_shard(shard_idx)
            shard_start = self._cumulative_tokens[shard_idx]
            local_start = pos - shard_start
            local_end = min(end - shard_start, len(shard))
            result.append(shard[local_start:local_end].astype(np.int64))
            pos = shard_start + local_end
            shard_idx += 1

        return np.concatenate(result)


def create_fineweb_dataloader(
    data_path: str,
    block_size: int,
    batch_size: int,
    split: str = 'train',
    num_workers: int = 4,
    pin_memory: bool = True,
    prefetch_factor: int = 2,
    distributed: bool = False,
    world_size: int = 1,
    rank: int = 0,
    seed: int = 42,
    shuffle: bool = True,
) -> DataLoader:
    """Create a DataLoader for the FineWeb dataset.

    Supports both single-GPU and distributed training. When sequence
    length or batch size changes during curriculum training, call this
    function again to build a new loader.

    Args:
        data_path: Path to directory containing data files
        block_size: Sequence length (tokens per sample)
        batch_size: Batch size per GPU
        split: Data split ('train' or 'val')
        num_workers: Number of dataloader workers
        pin_memory: Whether to pin memory for faster GPU transfer
        prefetch_factor: Number of batches to prefetch per worker
        distributed: Whether to use distributed sampling
        world_size: Total number of processes
        rank: Current process rank
        seed: Random seed for shuffling
        shuffle: Whether to shuffle data (typically True for train, False for val)

    Returns:
        DataLoader instance
    """
    dataset = FineWebDataset(
        data_path=data_path,
        block_size=block_size,
        split=split,
    )

    sampler = None
    if distributed:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
        )
        shuffle = False  # sampler handles shuffling

    # Avoid setting prefetch_factor when num_workers=0
    loader_kwargs = dict(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    if num_workers > 0:
        loader_kwargs['prefetch_factor'] = prefetch_factor

    return DataLoader(**loader_kwargs)


def estimate_dataset_size(data_path: str, split: str) -> Dict[str, Any]:
    """Estimate dataset size without loading all data.

    Args:
        data_path: Path to data directory
        split: Data split ('train' or 'val')

    Returns:
        Dictionary with 'num_tokens' and 'file_size_mb'
    """
    data_path = Path(data_path)

    # Try shard files first
    shard_files = sorted(data_path.glob(f"fineweb_{split}_*.bin"))
    if shard_files:
        total_bytes = sum(f.stat().st_size for f in shard_files)
        num_tokens = total_bytes // 2  # uint16 = 2 bytes
        file_size_mb = total_bytes / (1024 ** 2)
    else:
        # Fall back to .npy
        npy_path = data_path / f"{split}.npy"
        if npy_path.exists():
            total_bytes = npy_path.stat().st_size
            num_tokens = total_bytes // 2
            file_size_mb = total_bytes / (1024 ** 2)
        else:
            return {'num_tokens': 0, 'file_size_mb': 0.0}

    return {
        'num_tokens': num_tokens,
        'file_size_mb': file_size_mb,
    }
