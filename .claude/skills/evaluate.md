# Skill: Evaluate Model

Evaluate a trained model checkpoint on validation data.

## Usage

```
/evaluate <checkpoint_path>
```

## Description

This skill loads a trained model checkpoint and evaluates it on the validation set, computing loss, perplexity, and checking if the target performance was achieved.

## Parameters

- `checkpoint_path` - Path to checkpoint file (.pt)
- `--data_path` - Path to data (default: data/fineweb_10B)
- `--split` - Dataset split (train/val, default: val)
- `--batch_size` - Batch size for evaluation (default: 8)
- `--max_batches` - Limit evaluation batches (optional)

## Examples

### Evaluate best checkpoint
```bash
python scripts/evaluate.py \
    --checkpoint experiments/single_gpu/gpt_124M_muon_run1/checkpoints/best_checkpoint.pt \
    --data_path data/fineweb_10B
```

### Evaluate specific step
```bash
python scripts/evaluate.py \
    --checkpoint experiments/single_gpu/gpt_124M_muon_run1/checkpoints/checkpoint_1000.pt \
    --data_path data/fineweb_10B
```

### Using Makefile
```bash
make eval  # Evaluates latest best checkpoint
```

## What It Does

1. **Load Checkpoint**
   - Reads checkpoint file
   - Extracts model config
   - Restores model weights
   - Moves model to GPU

2. **Prepare Data**
   - Loads validation dataloader
   - Uses same block size as training
   - Configures batch size

3. **Evaluate**
   - Runs model on validation batches
   - Computes loss for each batch
   - Aggregates statistics
   - Calculates perplexity

4. **Report Results**
   - Validation loss
   - Perplexity
   - Tokens evaluated
   - Target achievement (≤3.28)

## Expected Output

```
Loading checkpoint from experiments/single_gpu/gpt_124M_muon_run1/checkpoints/best_checkpoint.pt
Creating model...
Model parameters: 124,439,808
Checkpoint step: 4050

Loading val data from data/fineweb_10B...
Loaded val data: 500,000,000 tokens from data/fineweb_10B/val.npy

Evaluating on val set...
100%|████████████████| 100/100 [00:45<00:00, 2.21batch/s]

==================================================
Evaluation Results
==================================================
Loss: 3.280000
Perplexity: 26.54
Tokens evaluated: 819,200
Batches: 100
==================================================

✓ Target validation loss (≤3.28) achieved!
```

## Output Interpretation

### Loss
- **Lower is better**
- Target: ≤3.28 (speedrun goal)
- Typical progression:
  - 100 steps: ~5.0
  - 1000 steps: ~4.0
  - 4050 steps: ~3.2-3.3

### Perplexity
- **exp(loss)**
- Measures model uncertainty
- Target: ~26.5 (exp(3.28))
- Interpretation: On average, model is "confused" between ~27 possible next tokens

### Tokens Evaluated
- Total tokens processed
- More is better for statistical significance
- Default: 100 batches × batch_size × seq_len

## Comparing Checkpoints

### Evaluate multiple checkpoints
```bash
for ckpt in experiments/single_gpu/gpt_124M_muon_run1/checkpoints/checkpoint_*.pt; do
    echo "Evaluating $ckpt"
    python scripts/evaluate.py --checkpoint $ckpt --max_batches 50
done
```

### Track best checkpoint
The trainer automatically saves:
- `best_checkpoint.pt` - Lowest validation loss
- `checkpoint_N.pt` - Regular intervals (every 500 steps)

## Troubleshooting

### Checkpoint not found
```bash
# List available checkpoints
ls experiments/single_gpu/gpt_124M_muon_run1/checkpoints/

# Use correct path
python scripts/evaluate.py --checkpoint experiments/.../best_checkpoint.pt
```

### Out of memory
```bash
# Reduce batch size
python scripts/evaluate.py --checkpoint path/to/ckpt --batch_size 2
```

### High perplexity
- Check if model trained properly
- Verify data quality
- Try earlier checkpoint
- Check for training instabilities

### Different results each run
- Model is deterministic in eval mode
- Small differences (<0.01) are normal
- Large differences indicate issue

## Use Cases

### 1. Monitor Training Progress
```bash
# Evaluate every N steps during training
python scripts/evaluate.py --checkpoint checkpoints/checkpoint_1000.pt
python scripts/evaluate.py --checkpoint checkpoints/checkpoint_2000.pt
python scripts/evaluate.py --checkpoint checkpoints/checkpoint_3000.pt
```

### 2. Model Selection
```bash
# Compare different configs
python scripts/evaluate.py --checkpoint experiments/single_gpu/gpt_124M_muon_run1/checkpoints/best_checkpoint.pt
python scripts/evaluate.py --checkpoint experiments/single_gpu/gpt_124M_normuon_run1/checkpoints/best_checkpoint.pt
```

### 3. Validate Target Achievement
```bash
# Check if speedrun goal achieved
python scripts/evaluate.py --checkpoint checkpoints/best_checkpoint.pt
# Look for: "✓ Target validation loss (≤3.28) achieved!"
```

### 4. Data Split Comparison
```bash
# Evaluate on train set
python scripts/evaluate.py --checkpoint checkpoints/best_checkpoint.pt --split train

# Evaluate on val set
python scripts/evaluate.py --checkpoint checkpoints/best_checkpoint.pt --split val

# Compare for overfitting
```

## Success Criteria

**Good Checkpoint**:
- Validation loss < 3.5 (basic)
- Validation loss ≤ 3.28 (target)
- Perplexity reasonable (~27)
- No NaN/Inf values

**Problem Indicators**:
- Loss > 5.0 after many steps
- Perplexity very high (>100)
- NaN loss
- Very different train vs val loss (overfitting)

## Related Skills

- `/train` - Train model to create checkpoints
- `/debug` - Debug evaluation issues
- `/test` - Test model components

## Agent Context

**Primary Agent**: Evaluation & Analysis Engineer
**Supporting Agents**: Model Engineer, Training Architect

**Continuity**: Log evaluation results in `.claude/Continuity.md`

## References

- `scripts/evaluate.py` - Evaluation script
- `nanogpt_speedrun/models/gpt.py` - Model implementation
- `USAGE.md` - Usage guide
- `TROUBLESHOOTING.md` - Common issues
