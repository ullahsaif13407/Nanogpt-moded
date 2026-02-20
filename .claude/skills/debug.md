# Skill: Debug Training

Debug training issues and diagnose problems.

## Usage

```
/debug [issue_type]
```

## Description

This skill helps diagnose and fix common training issues including NaN loss, slow training, out of memory, and convergence problems.

## Issue Types

1. `nan_loss` - Loss becomes NaN during training
2. `slow_training` - Training is slower than expected
3. `no_convergence` - Loss not decreasing
4. `oom` - Out of memory errors
5. `distributed` - Multi-GPU training issues
6. `data` - Data loading problems

## Diagnostic Workflow

### 1. NaN Loss 🔴

**Symptoms**:
- Loss shows `nan`
- Training stops or produces garbage

**Diagnostic Steps**:
```bash
# Check model outputs
python -c "
import torch
from nanogpt_speedrun.models import GPT, GPTConfig

config = GPTConfig(n_layer=2, n_head=2, n_embd=128)
model = GPT(config)
x = torch.randint(0, 500, (2, 16))
logits, loss = model(x, x)
print(f'Logits: min={logits.min()}, max={logits.max()}, has_nan={logits.isnan().any()}')
print(f'Loss: {loss}')
"

# Check gradients
pytest tests/test_models.py::test_gpt_gradient_flow -v

# Check optimizer
pytest tests/test_optimizers.py::test_muon_orthogonalization -v
```

**Common Causes & Fixes**:

1. **Learning rate too high**
   ```yaml
   # In configs/optimizer_muon.yaml
   optimizer:
     lr: 0.01  # Reduce from 0.023
   ```

2. **Mixed precision instability**
   ```yaml
   # In configs/training_schedule.yaml
   training:
     mixed_precision: "none"  # Disable temporarily
   ```

3. **Bad initialization**
   ```python
   # Check if this passes
   pytest tests/test_models.py::test_gpt_forward -v
   ```

4. **Gradient explosion**
   - Add gradient clipping (need to implement)
   - Reduce learning rate
   - Check for very large gradients

**Resolution**:
```bash
# Try reduced LR
python scripts/train.py \
    --config configs/model_124M.yaml \
    --num_gpus 1 \
    --data_path data/fineweb_10B
# After modifying optimizer.lr to 0.01
```

---

### 2. Slow Training 🐌

**Symptoms**:
- Tokens/sec much lower than expected
- Training taking too long
- Low GPU utilization

**Diagnostic Steps**:
```bash
# Check GPU utilization
nvidia-smi -l 1
# Should be 90-100% GPU utilization

# Check throughput
# Look for "Tokens/sec" in training output
# Expected: 50K-80K on H100

# Profile bottleneck
# Add timing in trainer.py
```

**Common Causes & Fixes**:

1. **Data loading bottleneck**
   ```yaml
   # In configs/training_schedule.yaml
   data:
     num_workers: 8  # Increase from 4
     prefetch_factor: 4  # Increase from 2
   ```

2. **Compilation not enabled**
   ```yaml
   # In configs/training_schedule.yaml
   training:
     compile_model: true  # Enable torch.compile
   ```

3. **Small batch size**
   ```yaml
   # In configs/training_schedule.yaml
   stages:
     - batch_size: 16  # Increase from 8
   ```

4. **CPU-GPU transfer**
   ```yaml
   data:
     pin_memory: true  # Enable if not already
   ```

**Resolution**:
```bash
# After config changes
python scripts/train.py --config configs/model_124M.yaml --num_gpus 1
# Monitor throughput improvement
```

---

### 3. No Convergence 📉

**Symptoms**:
- Loss not decreasing
- Loss plateaus early
- Model not learning

**Diagnostic Steps**:
```bash
# Check data loading
python -c "
from nanogpt_speedrun.data import create_fineweb_dataloader
loader = create_fineweb_dataloader('data/fineweb_10B', 1024, 2, 'train')
batch = next(iter(loader))
print(f'Input shape: {batch[\"input_ids\"].shape}')
print(f'Label shape: {batch[\"labels\"].shape}')
print(f'Input range: {batch[\"input_ids\"].min()}-{batch[\"input_ids\"].max()}')
"

# Check model can overfit
# Train on tiny dataset (single batch)

# Check optimizer is updating
pytest tests/test_optimizers.py::test_muon_step -v
```

**Common Causes & Fixes**:

1. **Learning rate too low**
   ```yaml
   optimizer:
     lr: 0.03  # Increase from 0.023
   ```

2. **Bad data**
   - Verify data downloaded correctly
   - Check tokenization is correct
   - Ensure train/val split proper

3. **Frozen parameters**
   ```python
   # Check all parameters have gradients
   pytest tests/test_models.py::test_gpt_gradient_flow -v
   ```

4. **Wrong loss function**
   - Verify cross-entropy is correct
   - Check labels are not shifted incorrectly

**Resolution**:
```bash
# Try increased LR
python scripts/train.py --config configs/model_124M.yaml --num_gpus 1
# Watch loss after 100 steps
```

---

### 4. Out of Memory 💾

**Symptoms**:
- `RuntimeError: CUDA out of memory`
- Training crashes
- Unable to start training

**Diagnostic Steps**:
```bash
# Check GPU memory
nvidia-smi

# Check model size
python -c "
from nanogpt_speedrun.models import create_gpt_124M
model = create_gpt_124M()
print(f'Parameters: {model.get_num_params():,}')
print(f'Estimated memory (bf16): {model.get_num_params() * 2 / 1e9:.2f} GB')
"

# Check batch size
cat configs/training_schedule.yaml | grep batch_size
```

**Common Causes & Fixes**:

1. **Batch size too large**
   ```yaml
   # In configs/training_schedule.yaml
   stages:
     - batch_size: 4  # Reduce from 8
       micro_batch_size: 1024  # Reduce from 2048
   ```

2. **Enable gradient accumulation**
   ```yaml
   training:
     gradient_accumulation_steps: 4  # Accumulate over 4 steps
   ```

3. **Reduce sequence length**
   ```yaml
   model:
     block_size: 512  # Reduce from 1024
   ```

4. **Use gradient checkpointing** (need to implement)

**Resolution**:
```bash
# After reducing batch size
python scripts/train.py --config configs/model_124M.yaml --num_gpus 1
```

---

### 5. Distributed Training Issues 🌐

**Symptoms**:
- NCCL errors
- Timeout errors
- Different results than single GPU
- GPUs not all utilized

**Diagnostic Steps**:
```bash
# Check GPU visibility
nvidia-smi

# Check NCCL
export NCCL_DEBUG=INFO
python scripts/train.py --num_gpus 2

# Test DDP
pytest tests/test_distributed.py -v  # If exists
```

**Common Causes & Fixes**:

1. **Stale processes**
   ```bash
   pkill -9 python
   ```

2. **NCCL configuration**
   ```bash
   export NCCL_IB_DISABLE=1  # Disable InfiniBand
   export NCCL_DEBUG=INFO
   ```

3. **Gradient inconsistency**
   - Verify DDP wrapping correct
   - Check sampler is distributed
   - Ensure batch size is per GPU

4. **Timeout**
   ```python
   # In distributed.py, increase timeout
   torch.distributed.init_process_group(
       backend='nccl',
       timeout=datetime.timedelta(minutes=30),
   )
   ```

**Resolution**:
```bash
# After fixes
python scripts/train.py --num_gpus 2
# Verify all GPUs utilized
nvidia-smi -l 1
```

---

### 6. Data Loading Problems 📊

**Symptoms**:
- File not found errors
- Slow data iteration
- Wrong data shapes
- Data loading crashes

**Diagnostic Steps**:
```bash
# Check data exists
ls -lh data/fineweb_10B/

# Test data loading
python -c "
from nanogpt_speedrun.data import FineWebDataset
dataset = FineWebDataset('data/fineweb_10B', 1024, 'train')
print(f'Dataset size: {len(dataset)}')
sample = dataset[0]
print(f'Sample keys: {sample.keys()}')
print(f'Input shape: {sample[\"input_ids\"].shape}')
"

# Test dataloader
python -c "
from nanogpt_speedrun.data import create_fineweb_dataloader
loader = create_fineweb_dataloader('data/fineweb_10B', 1024, 2, 'train')
import time
start = time.time()
for i, batch in enumerate(loader):
    if i >= 10: break
elapsed = time.time() - start
print(f'10 batches in {elapsed:.2f}s ({10/elapsed:.2f} batch/s)')
"
```

**Common Causes & Fixes**:

1. **Data not downloaded**
   ```bash
   python scripts/download_fineweb.py --num_tokens 10B
   ```

2. **Wrong path**
   ```bash
   # Use correct path
   python scripts/train.py --data_path data/fineweb_10B
   ```

3. **Slow loading**
   ```yaml
   data:
     num_workers: 8
     prefetch_factor: 4
     pin_memory: true
   ```

4. **Corrupted data**
   ```bash
   # Re-download
   rm -rf data/fineweb_10B
   python scripts/download_fineweb.py --num_tokens 10B
   ```

**Resolution**:
```bash
# After fixes
python scripts/train.py --config configs/model_124M.yaml --data_path data/fineweb_10B
```

---

## Quick Diagnostic Commands

### Check Everything
```bash
make test                # Run all unit tests
make eval                # Evaluate best checkpoint
nvidia-smi               # Check GPU status
cat logs/metrics.jsonl   # View training logs
```

### Model Health Check
```bash
pytest tests/test_models.py -v
pytest tests/test_optimizers.py -v
```

### Training Health Check
```bash
# Train for 10 steps
python scripts/train.py --config configs/model_124M.yaml --num_gpus 1 --data_path data/fineweb_10B
# Stop after 10 steps, check:
# - Loss is finite (not NaN)
# - Loss is decreasing
# - GPU utilization high
# - No errors
```

---

## Debugging Workflow

1. **Reproduce Issue**: Run minimal example that shows problem
2. **Isolate Component**: Identify which component (model, optimizer, data)
3. **Run Tests**: Use unit tests to verify component works
4. **Check Logs**: Review error messages and stack traces
5. **Try Fixes**: Apply fixes one at a time
6. **Validate**: Verify fix resolves issue
7. **Document**: Update `.claude/Continuity.md` with solution

---

## When to Ask for Help

1. **Issue persists** after trying all fixes
2. **Multiple issues** compound on each other
3. **Unclear root cause** from diagnostics
4. **Hardware issues** (GPU malfunction, etc.)

Update `.claude/Continuity.md` with:
- Issue description
- Diagnostic steps tried
- Error messages
- System info

---

## Related Skills

- `/test` - Run unit tests
- `/train` - Start training after debugging
- `/evaluate` - Validate fix worked

## Agent Context

**Primary Agent**: Training Architect, relevant specialist for issue type
**Supporting Agents**: Testing Engineer, Performance Engineer

**Continuity**: Log issues and resolutions in `.claude/Continuity.md`

## References

- `TROUBLESHOOTING.md` - Comprehensive troubleshooting guide
- `tests/` - Unit tests for validation
- `.claude/Continuity.md` - Known issues and resolutions
