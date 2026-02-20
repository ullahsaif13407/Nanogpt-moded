# Skill: Train Model

Train the NanoGPT model with specified configuration.

## Usage

```
/train [options]
```

## Description

This skill trains the GPT model using the specified configuration. It handles single GPU or multi-GPU training, manages checkpointing, and provides real-time training metrics.

## Parameters

- `--config` - Model configuration (default: configs/model_124M.yaml)
- `--optimizer` - Optimizer configuration (default: configs/optimizer_muon.yaml)
- `--gpus` - Number of GPUs (default: auto-detect)
- `--resume` - Checkpoint to resume from (optional)
- `--steps` - Max training steps (default: 4050)

## Examples

### Basic training (single GPU)
```bash
python scripts/train.py \
    --config configs/model_124M.yaml \
    --optimizer_config configs/optimizer_muon.yaml \
    --num_gpus 1 \
    --data_path data/fineweb_10B
```

### Multi-GPU training
```bash
python scripts/train.py \
    --config configs/model_124M.yaml \
    --num_gpus 4 \
    --data_path data/fineweb_10B
```

### Resume training
```bash
python scripts/train.py \
    --config configs/model_124M.yaml \
    --resume_from experiments/single_gpu/gpt_124M_muon_run1/checkpoints/checkpoint_1000.pt \
    --data_path data/fineweb_10B
```

### Using Makefile
```bash
make train              # Single GPU
make train-multi        # Auto-detect GPUs
```

## What It Does

1. **Loads Configuration**
   - Reads model config (architecture)
   - Reads optimizer config (learning rate, etc.)
   - Reads training config (schedule, batch size)
   - Merges configs with CLI args

2. **Setups Training**
   - Detects or uses specified GPUs
   - Creates model (124M or 324M)
   - Initializes Muon optimizer
   - Sets up learning rate scheduler
   - Creates data loaders (train & val)

3. **Training Loop**
   - Runs for specified number of steps
   - Computes forward pass and loss
   - Backpropagates gradients
   - Updates parameters with Muon
   - Logs metrics (loss, LR, throughput)
   - Evaluates periodically
   - Saves checkpoints

4. **Output**
   - Checkpoints: `experiments/{single|multi}_gpu/{name}/checkpoints/`
   - Logs: `experiments/{single|multi}_gpu/{name}/logs/metrics.jsonl`
   - Config: `experiments/{single|multi}_gpu/{name}/config.yaml`

## Expected Output

```
Loading configurations...
Detecting GPUs...
Using single GPU: NVIDIA H100

Creating model...
Initialized GPT model with 124,439,808 parameters
Model parameters: 124,439,808

Creating optimizer...
Creating dataloaders...
Loaded train data: 9,500,000,000 tokens from data/fineweb_10B/train.npy
Loaded val data: 500,000,000 tokens from data/fineweb_10B/val.npy

Creating trainer...
Output directory: experiments/single_gpu/gpt_124M_muon_run1

==================================================
Starting training
==================================================

Step 10/4050 | Loss: 8.234 | LR: 0.002300 | Tokens/sec: 45000
Step 20/4050 | Loss: 7.456 | LR: 0.004600 | Tokens/sec: 48000
...
Step 100/4050 | Loss: 4.123 | LR: 0.023000 | Tokens/sec: 52000
Validation loss: 4.056
```

## Monitoring

### Real-time metrics
Watch training output for:
- Loss (should decrease)
- Learning rate (warmup → plateau → decay)
- Tokens/sec (throughput)

### Log files
```bash
# View training metrics
cat experiments/single_gpu/gpt_124M_muon_run1/logs/metrics.jsonl | jq

# Tail logs in real-time
tail -f experiments/single_gpu/gpt_124M_muon_run1/logs/metrics.jsonl
```

### GPU utilization
```bash
# Monitor GPU usage
nvidia-smi -l 1

# Or use nvtop
nvtop
```

## Troubleshooting

### Out of Memory
- Reduce batch size in `configs/training_schedule.yaml`
- Enable gradient accumulation
- Use smaller model (reduce layers)

### NaN Loss
- Reduce learning rate
- Check data quality
- Disable mixed precision temporarily

### Slow training
- Enable torch.compile (set `compile_model: true`)
- Increase dataloader workers
- Check GPU utilization

### Data not found
```bash
python scripts/download_fineweb.py --num_tokens 10B
```

## Success Criteria

**After 100 steps** (~5 mins on H100):
- Loss decreases from ~8 to ~4-5
- No NaN or inf values
- GPU utilization > 80%

**After 1000 steps** (~30 mins):
- Loss ~3.8-4.2
- Validation loss ~3.9-4.3
- Checkpoint saved

**After 4050 steps** (full training):
- Validation loss ≤ 3.28 (target)
- Checkpoints saved every 500 steps
- Best checkpoint tracked

## Related Skills

- `/evaluate` - Evaluate trained checkpoint
- `/debug` - Debug training issues
- `/test` - Run unit tests before training

## Agent Context

**Primary Agent**: Training Architect
**Supporting Agents**: Model Engineer, Data Engineer, DevOps Engineer

**Continuity**: Updates `.claude/Continuity.md` with training results

## References

- `nanogpt_speedrun/training/trainer.py` - Training loop
- `scripts/train.py` - CLI interface
- `configs/` - Configuration files
- `USAGE.md` - Comprehensive usage guide
