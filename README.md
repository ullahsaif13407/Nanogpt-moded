# NanoGPT Speedrun

High-performance GPT training speedrun implementation based on [KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt).

## Goal

Train 124M/324M parameter models to ≤3.28 validation loss on FineWeb in minimum time.

## Quick Start

### Single GPU Training
```bash
python scripts/train.py \
    --config configs/model_124M.yaml \
    --optimizer_config configs/optimizer_muon.yaml \
    --num_gpus 1 \
    --data_path data/fineweb_10B
```

### Multi-GPU Training (Auto-detect)
```bash
python scripts/train.py \
    --config configs/model_124M.yaml \
    --optimizer_config configs/optimizer_muon.yaml \
    --data_path data/fineweb_10B
```

### Multi-GPU Training (Explicit with torchrun)
```bash
torchrun --nproc_per_node=8 scripts/train.py \
    --config configs/model_124M.yaml \
    --optimizer_config configs/optimizer_normuon.yaml \
    --data_path data/fineweb_10B
```

## Project Structure

```
nanogpt_speedrun/
├── .claude/                      # Claude skills & project context
│   ├── Agent.md                 # Agent roles & responsibilities
│   ├── Continuity.md            # Project state & decisions
│   └── skills/                  # Task skills (train, eval, debug, etc.)
├── configs/                      # YAML configurations
├── nanogpt_speedrun/            # Main package
│   ├── models/                  # Model architectures
│   ├── optimizers/              # Optimizer implementations
│   ├── data/                    # Data pipeline
│   ├── training/                # Training infrastructure
│   ├── kernels/                 # Custom Triton kernels
│   ├── evaluation/              # Evaluation utilities
│   └── utils/                   # General utilities
├── scripts/                     # Executable scripts
├── experiments/                 # Training outputs
│   ├── single_gpu/             # Single GPU experiments
│   └── multi_gpu/              # Multi-GPU experiments
└── tests/                       # Unit & integration tests
```

## Key Features

- **Muon Optimizer**: Momentum-based optimization with Newton-Schulz orthogonalization
- **RoPE Positional Encoding**: With YaRN dynamic scaling
- **QK-Normalized Attention**: With Flash Attention 3 support
- **Multi-Token Prediction**: Scheduled auxiliary task
- **Multi-Stage Training**: Curriculum learning with dynamic batch sizes
- **Flexible GPU Configuration**: CLI-based single/multi-GPU support with auto-detection
- **Claude Skills System**: Agent roles, continuity tracking, and task skills for efficient collaboration

## Claude Skills & Project Context

This project includes a comprehensive **Claude skills system** in `.claude/`:

- **Agent.md**: 10 specialized agent roles (Training Architect, Model Engineer, etc.)
- **Continuity.md**: Tracks project state, decisions, and context across sessions
- **skills/**: Task guides for training, evaluation, debugging, testing, and data management

**For new projects**: See `.claude/PROJECT_TEMPLATE_GUIDE.md` for creating this structure.

This system ensures continuous context and efficient collaboration across work sessions.

## Installation

```bash
pip install -r requirements.txt
```

## Development

Run tests:
```bash
pytest tests/
```

## License

MIT
