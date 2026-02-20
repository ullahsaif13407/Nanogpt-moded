# Skill: Run Tests

Run unit tests and validation checks.

## Usage

```
/test [test_type]
```

## Description

This skill runs unit tests to verify code correctness, validate implementations, and catch regressions.

## Test Types

- `all` - Run all tests (default)
- `models` - Test model components
- `optimizers` - Test optimizer implementations
- `data` - Test data loading
- `quick` - Run fast tests only

## Examples

### Run all tests
```bash
pytest tests/ -v

# Or using Makefile
make test
```

### Run specific test file
```bash
pytest tests/test_models.py -v
pytest tests/test_optimizers.py -v
```

### Run specific test
```bash
pytest tests/test_models.py::test_gpt_forward -v
pytest tests/test_optimizers.py::test_muon_orthogonalization -v
```

### Run with output
```bash
pytest tests/ -v -s
```

## Test Coverage

### Model Tests (`test_models.py`)

**RoPE Tests**:
- ✅ `test_rope_forward` - Forward pass correctness
- ✅ `test_rope_orthogonality` - Norm preservation

**Attention Tests**:
- ✅ `test_attention_forward` - Multi-head attention

**MLP Tests**:
- ✅ `test_mlp_forward` - MLP with ReLU²

**Transformer Block Tests**:
- ✅ `test_transformer_block_forward` - Full block

**GPT Tests**:
- ✅ `test_gpt_forward` - Model forward pass
- ✅ `test_gpt_gradient_flow` - Gradients flow to all parameters
- ✅ `test_gpt_parameter_count` - ~124M parameters
- ✅ `test_gpt_generation` - Text generation

### Optimizer Tests (`test_optimizers.py`)

**Muon Tests**:
- ✅ `test_muon_initialization` - Optimizer init
- ✅ `test_muon_step` - Parameter updates
- ✅ `test_muon_orthogonalization` - Orthogonality error < 0.1
- ✅ `test_muon_weight_decay` - Weight decay applied
- ✅ `test_muon_momentum` - Momentum accumulation
- ✅ `test_muon_with_different_param_shapes` - 1D, 2D, 4D params

## Expected Output

```bash
$ pytest tests/ -v

tests/test_models.py::test_rope_forward PASSED                    [ 5%]
tests/test_models.py::test_rope_orthogonality PASSED              [10%]
tests/test_models.py::test_attention_forward PASSED               [15%]
tests/test_models.py::test_mlp_forward PASSED                     [20%]
tests/test_models.py::test_transformer_block_forward PASSED       [25%]
tests/test_models.py::test_gpt_forward PASSED                     [30%]
tests/test_models.py::test_gpt_gradient_flow PASSED               [35%]
tests/test_models.py::test_gpt_parameter_count PASSED             [40%]
tests/test_models.py::test_gpt_generation PASSED                  [45%]
tests/test_optimizers.py::test_muon_initialization PASSED         [50%]
tests/test_optimizers.py::test_muon_step PASSED                   [55%]
tests/test_optimizers.py::test_muon_orthogonalization PASSED      [60%]
tests/test_optimizers.py::test_muon_weight_decay PASSED           [65%]
tests/test_optimizers.py::test_muon_momentum PASSED               [70%]
tests/test_optimizers.py::test_muon_with_different_param_shapes PASSED [75%]

========================== 16 passed in 12.34s ==========================
```

## Test Guidelines

### Before Training

Always run tests before starting training:
```bash
make test
```

Ensures:
- Model forward/backward working
- Optimizer updating parameters correctly
- No obvious bugs

### After Code Changes

Run relevant tests:
```bash
# After modifying model
pytest tests/test_models.py -v

# After modifying optimizer
pytest tests/test_optimizers.py -v
```

### Before Committing

Run full test suite:
```bash
pytest tests/ -v
```

All tests should pass before committing.

## Interpreting Test Results

### All Tests Pass ✅
```
========================== 16 passed in 12.34s ==========================
```
- Code is working correctly
- Safe to proceed with training
- Ready to commit

### Some Tests Fail ❌
```
tests/test_optimizers.py::test_muon_orthogonalization FAILED      [60%]
========================== 1 failed, 15 passed in 12.34s ==========================
```
- Identify which test failed
- Read error message
- Fix the issue
- Re-run tests

### Test Errors 💥
```
tests/test_models.py::test_gpt_forward ERROR                      [30%]
```
- Import error or setup issue
- Check dependencies installed
- Verify file paths correct

## Common Test Failures

### 1. Orthogonalization Test Fails

**Error**:
```
AssertionError: Orthogonality error too high: 0.234
```

**Cause**: Newton-Schulz not converging

**Fix**:
- Increase iterations (5 → 10)
- Check normalization
- Verify matrix multiplication correct

### 2. Gradient Flow Test Fails

**Error**:
```
AssertionError: Zero gradient for transformer.h.0.attn.c_attn.weight
```

**Cause**: Gradients not flowing to some parameters

**Fix**:
- Check residual connections
- Verify layer norm setup
- Ensure no detached tensors

### 3. Parameter Count Test Fails

**Error**:
```
AssertionError: Expected ~124M params, got 156,000,000
```

**Cause**: Model configuration changed

**Fix**:
- Update test expectations
- Or fix model configuration
- Verify weight tying

### 4. Generation Test Fails

**Error**:
```
RuntimeError: CUDA out of memory
```

**Cause**: GPU memory insufficient for test

**Fix**:
```python
# Use CPU for tests
@pytest.fixture
def device():
    return torch.device('cpu')
```

## Adding New Tests

### Test Structure

```python
def test_new_feature():
    """Test description."""
    # Setup
    model = create_model()
    input_data = create_input()

    # Execute
    output = model(input_data)

    # Assert
    assert output.shape == expected_shape
    assert not output.isnan().any()
    assert output.sum() > 0
```

### Numerical Tests

```python
def test_numerical_property():
    """Test numerical property."""
    # Create data
    x = torch.randn(10, 10)

    # Apply operation
    y = normalize(x)

    # Check property with tolerance
    assert torch.allclose(y.norm(), torch.tensor(1.0), rtol=1e-4)
```

### Gradient Tests

```python
def test_gradients():
    """Test gradient computation."""
    model = Model()
    x = torch.randn(2, 10, requires_grad=True)

    # Forward and backward
    y = model(x)
    loss = y.sum()
    loss.backward()

    # Check gradients exist and non-zero
    assert x.grad is not None
    assert x.grad.abs().sum() > 0
```

## Test Configuration

### pytest.ini

```ini
[pytest]
testpaths = tests
python_files = test_*.py
python_classes = Test*
python_functions = test_*
addopts =
    -v
    --strict-markers
    --tb=short
    --disable-warnings
```

### Markers

```python
@pytest.mark.slow
def test_slow_operation():
    """Long-running test."""
    pass

@pytest.mark.gpu
def test_gpu_operation():
    """Requires GPU."""
    pass
```

Run with:
```bash
pytest tests/ -v -m "not slow"  # Skip slow tests
pytest tests/ -v -m "gpu"       # Only GPU tests
```

## Continuous Testing

### Watch Mode (Manual)

```bash
# In one terminal
watch -n 5 pytest tests/test_models.py -v

# In another terminal
# Edit code and watch tests automatically run
```

### Pre-commit Hook (Manual)

```bash
# .git/hooks/pre-commit
#!/bin/bash
pytest tests/ -v
if [ $? -ne 0 ]; then
    echo "Tests failed. Commit aborted."
    exit 1
fi
```

## Performance Testing

### Benchmark Throughput

```python
import time
import torch
from nanogpt_speedrun.models import create_gpt_124M

model = create_gpt_124M().cuda()
x = torch.randint(0, 50257, (8, 1024)).cuda()

# Warmup
for _ in range(10):
    logits, loss = model(x, x)

# Benchmark
start = time.time()
for _ in range(100):
    logits, loss = model(x, x)
elapsed = time.time() - start

tokens_per_sec = (8 * 1024 * 100) / elapsed
print(f"Throughput: {tokens_per_sec:.0f} tokens/sec")
```

### Memory Profiling

```python
import torch
from nanogpt_speedrun.models import create_gpt_124M

torch.cuda.reset_peak_memory_stats()

model = create_gpt_124M().cuda()
x = torch.randint(0, 50257, (8, 1024)).cuda()

logits, loss = model(x, x)
loss.backward()

peak_memory = torch.cuda.max_memory_allocated() / 1e9
print(f"Peak memory: {peak_memory:.2f} GB")
```

## Integration Testing

### End-to-End Test

```bash
# Quick training test (10 steps)
python scripts/train.py \
    --config configs/model_124M.yaml \
    --num_gpus 1 \
    --data_path data/fineweb_10B
# Stop after 10 steps

# Verify:
# - Loss decreased
# - No NaN/Inf
# - Checkpoint saved
# - Logs written
```

### Evaluation Test

```bash
# Evaluate any checkpoint
python scripts/evaluate.py \
    --checkpoint experiments/.../checkpoint_10.pt \
    --data_path data/fineweb_10B \
    --max_batches 10

# Verify:
# - Loads successfully
# - Computes loss
# - No errors
```

## Related Skills

- `/train` - Train after tests pass
- `/debug` - Debug test failures
- `/evaluate` - Evaluate after training

## Agent Context

**Primary Agent**: Testing & Validation Engineer
**Supporting Agents**: Model Engineer, Optimizer Specialist

**Continuity**: Log test failures in `.claude/Continuity.md`

## References

- `tests/` - Test files
- `pytest.ini` - Pytest configuration
- `IMPLEMENTATION_STATUS.md` - What's tested
