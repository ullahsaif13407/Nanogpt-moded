# Skill: Data Management

Manage datasets for training and evaluation.

## Usage

```
/data <action>
```

## Actions

- `download` - Download and prepare dataset
- `info` - Show dataset information
- `validate` - Validate dataset integrity
- `clean` - Clean up data files

## Examples

### Download FineWeb
```bash
python scripts/download_fineweb.py \
    --output_dir data/fineweb_10B \
    --num_tokens 10B

# Or using Makefile
make download
```

### Get dataset info
```bash
python -c "
from nanogpt_speedrun.data import estimate_dataset_size
info = estimate_dataset_size('data/fineweb_10B', 'train')
print(f'Train tokens: {info[\"num_tokens\"]:,}')
print(f'File size: {info[\"file_size_mb\"]:.2f} MB')

info = estimate_dataset_size('data/fineweb_10B', 'val')
print(f'Val tokens: {info[\"num_tokens\"]:,}')
print(f'File size: {info[\"file_size_mb\"]:.2f} MB')
"
```

### Validate dataset
```bash
python -c "
from nanogpt_speedrun.data import FineWebDataset
dataset = FineWebDataset('data/fineweb_10B', 1024, 'train')
print(f'Dataset size: {len(dataset):,} sequences')
sample = dataset[0]
print(f'Sample shape: {sample[\"input_ids\"].shape}')
print(f'Token range: {sample[\"input_ids\"].min()}-{sample[\"input_ids\"].max()}')
print('✓ Dataset valid')
"
```

## Dataset Overview

### FineWeb Dataset

**Description**: Large-scale web text corpus curated by HuggingFace

**Sizes**:
- 10B tokens (~5GB) - Testing
- 100B tokens (~50GB) - Medium training
- 1T tokens (~500GB) - Full corpus

**Source**: https://huggingface.co/datasets/HuggingFaceFW/fineweb

**Format**: Memory-mapped numpy arrays (uint16)

**Structure**:
```
data/fineweb_10B/
├── train.npy    # Training data
└── val.npy      # Validation data
```

## Download Process

### Step-by-Step

1. **Download Dataset**
   ```bash
   python scripts/download_fineweb.py --num_tokens 10B
   ```

2. **What Happens**:
   - Loads FineWeb from HuggingFace
   - Tokenizes using GPT-2 tokenizer
   - Splits into train/val (99%/1%)
   - Saves as memory-mapped numpy arrays

3. **Duration**:
   - 10B tokens: 10-30 minutes
   - 100B tokens: 1-3 hours
   - 1T tokens: 10-20 hours

4. **Disk Space**:
   - 10B tokens: ~5GB
   - 100B tokens: ~50GB
   - 1T tokens: ~500GB

### Configuration

```bash
python scripts/download_fineweb.py \
    --output_dir data/fineweb_custom \
    --num_tokens 10B \
    --val_split 0.01
```

**Parameters**:
- `--output_dir` - Where to save data
- `--num_tokens` - Dataset size (10B, 100B, 1T)
- `--val_split` - Fraction for validation (default: 0.01)

## Dataset Information

### Properties

**Train Set**:
- Tokens: ~9.9B (for 10B download)
- Sequences: ~9.6M (at 1024 seq len)
- File size: ~4.95GB
- Format: uint16 numpy array

**Val Set**:
- Tokens: ~100M (for 10B download)
- Sequences: ~97K (at 1024 seq len)
- File size: ~50MB
- Format: uint16 numpy array

### Statistics

```bash
# Get detailed stats
python -c "
from nanogpt_speedrun.data import FineWebDataset
import numpy as np

dataset = FineWebDataset('data/fineweb_10B', 1024, 'train')
print(f'Dataset: {len(dataset):,} sequences')

# Sample statistics
sample = dataset[0]
tokens = sample['input_ids'].numpy()
print(f'Unique tokens: {len(np.unique(tokens))}')
print(f'Token distribution:')
print(f'  Min: {tokens.min()}')
print(f'  Max: {tokens.max()}')
print(f'  Mean: {tokens.mean():.2f}')
print(f'  Std: {tokens.std():.2f}')
"
```

## Data Validation

### Check Dataset Integrity

```bash
python -c "
from nanogpt_speedrun.data import FineWebDataset
import torch

# Load dataset
dataset = FineWebDataset('data/fineweb_10B', 1024, 'train')

# Check samples
for i in range(10):
    sample = dataset[i]

    # Check shape
    assert sample['input_ids'].shape == (1024,), f'Bad shape: {sample[\"input_ids\"].shape}'
    assert sample['labels'].shape == (1024,), f'Bad shape: {sample[\"labels\"].shape}'

    # Check token range
    assert sample['input_ids'].min() >= 0, 'Negative token'
    assert sample['input_ids'].max() < 50257, 'Token out of range'

    # Check labels are shifted
    assert torch.equal(sample['labels'], sample['input_ids']), 'Labels not shifted'

print('✓ All checks passed')
"
```

### Common Issues

**1. File not found**:
```bash
# Check files exist
ls -lh data/fineweb_10B/
# Should show train.npy and val.npy
```

**2. Corrupted data**:
```bash
# Re-download
rm -rf data/fineweb_10B
python scripts/download_fineweb.py --num_tokens 10B
```

**3. Wrong format**:
```bash
# Check numpy format
python -c "
import numpy as np
data = np.memmap('data/fineweb_10B/train.npy', dtype=np.uint16, mode='r')
print(f'Data type: {data.dtype}')
print(f'Data size: {len(data):,} tokens')
"
```

## Data Loading Performance

### Benchmark Dataloader

```bash
python -c "
from nanogpt_speedrun.data import create_fineweb_dataloader
import time

loader = create_fineweb_dataloader(
    'data/fineweb_10B',
    block_size=1024,
    batch_size=8,
    split='train',
    num_workers=4
)

# Time 100 batches
start = time.time()
for i, batch in enumerate(loader):
    if i >= 100:
        break
elapsed = time.time() - start

batches_per_sec = 100 / elapsed
tokens_per_sec = 100 * 8 * 1024 / elapsed

print(f'Batches/sec: {batches_per_sec:.2f}')
print(f'Tokens/sec: {tokens_per_sec:.0f}')
"
```

**Expected Performance**:
- Batches/sec: 50-100
- Tokens/sec: 400K-800K

### Optimization Tips

1. **Increase workers**:
   ```yaml
   data:
     num_workers: 8  # More workers
   ```

2. **Increase prefetch**:
   ```yaml
   data:
     prefetch_factor: 4  # More prefetch
   ```

3. **Enable pinned memory**:
   ```yaml
   data:
     pin_memory: true
   ```

4. **Use SSD**:
   - Store data on SSD not HDD
   - Faster random access

## Dataset Variants

### Different Sequence Lengths

```python
# Short sequences (faster)
dataset_512 = FineWebDataset('data/fineweb_10B', 512, 'train')

# Long sequences (more context)
dataset_2048 = FineWebDataset('data/fineweb_10B', 2048, 'train')
```

**Trade-offs**:
- Shorter: Faster, less memory, less context
- Longer: Slower, more memory, more context

### Custom Train/Val Split

```bash
python scripts/download_fineweb.py \
    --output_dir data/fineweb_10B_custom \
    --num_tokens 10B \
    --val_split 0.05  # 5% validation
```

## Data Preprocessing

### Tokenization Details

**Tokenizer**: GPT-2 BPE
**Vocab size**: 50,257
**Special tokens**:
- PAD: 50256 (same as EOS)
- EOS: 50256
- BOS: 50256 (added manually)

**Encoding**:
```python
from nanogpt_speedrun.data import get_tokenizer

tokenizer = get_tokenizer()
text = "Hello, world!"
tokens = tokenizer.encode(text)
print(f'Tokens: {tokens}')
print(f'Decoded: {tokenizer.decode(tokens)}')
```

### BOS Token Addition

FineWeb documents start with BOS token:
```python
# Each document
tokens = [BOS] + document_tokens
```

This helps model learn document boundaries.

## Storage Management

### Disk Usage

```bash
# Check data directory size
du -sh data/fineweb_10B/

# Expected:
# 10B:  ~5GB
# 100B: ~50GB
# 1T:   ~500GB
```

### Cleanup

```bash
# Remove all data
rm -rf data/fineweb_10B/

# Remove specific split
rm data/fineweb_10B/val.npy

# Clean all experiments and data
make clean-all  # WARNING: Deletes everything
```

## Alternative Datasets

### C4

```python
# Modify download script for C4
from datasets import load_dataset
dataset = load_dataset('c4', 'en', split='train', streaming=True)
```

### The Pile

```python
# Modify download script for The Pile
from datasets import load_dataset
dataset = load_dataset('EleutherAI/pile', split='train', streaming=True)
```

### Custom Dataset

```python
# Create custom dataset
import numpy as np

# Your tokenized data
tokens = [...]  # List of token IDs

# Save as numpy array
train_tokens = np.array(tokens, dtype=np.uint16)
np.save('data/custom/train.npy', train_tokens)
```

## Data Quality Checks

### Token Distribution

```bash
python -c "
from nanogpt_speedrun.data import FineWebDataset
import numpy as np
import matplotlib.pyplot as plt

dataset = FineWebDataset('data/fineweb_10B', 1024, 'train')

# Sample 1000 sequences
tokens = []
for i in range(1000):
    sample = dataset[i]
    tokens.extend(sample['input_ids'].tolist())

# Plot distribution
plt.hist(tokens, bins=100)
plt.xlabel('Token ID')
plt.ylabel('Frequency')
plt.title('Token Distribution')
plt.savefig('token_distribution.png')
print('Saved to token_distribution.png')
"
```

### Sequence Length Analysis

```bash
python -c "
from nanogpt_speedrun.data import FineWebDataset

dataset = FineWebDataset('data/fineweb_10B', 1024, 'train')

print(f'Total sequences: {len(dataset):,}')
print(f'Sequence length: {1024}')
print(f'Total tokens: {len(dataset) * 1024:,}')
print(f'Coverage: {len(dataset) * 1024 / 10_000_000_000 * 100:.1f}% of 10B')
"
```

## Related Skills

- `/train` - Train on downloaded data
- `/evaluate` - Evaluate on validation data
- `/debug` - Debug data loading issues

## Agent Context

**Primary Agent**: Data Engineer
**Supporting Agents**: DevOps Engineer, Training Architect

**Continuity**: Log dataset info in `.claude/Continuity.md`

## References

- `scripts/download_fineweb.py` - Download script
- `nanogpt_speedrun/data/fineweb.py` - Dataset implementation
- `nanogpt_speedrun/data/tokenizer.py` - Tokenization
- `USAGE.md` - Usage guide
