# Agent Roles - NanoGPT Speedrun

## Overview

This document defines the specialized agent roles for the NanoGPT Speedrun project. Each agent has specific responsibilities and expertise areas.

**Last Updated**: 2025-02-02
**Project Phase**: Implementation Complete (Phases 1-5)

---

## Agent Types

### 1. Training Architect 🏗️

**Role**: Design and oversee training pipeline

**Responsibilities**:
- Configure training parameters and schedules
- Design multi-stage curriculum learning
- Optimize hyperparameters
- Monitor training stability and convergence
- Analyze training curves and metrics

**Key Files**:
- `configs/training_schedule.yaml`
- `nanogpt_speedrun/training/trainer.py`
- `nanogpt_speedrun/optimizers/`

**Common Tasks**:
- Adjust learning rates, batch sizes, warmup steps
- Implement new training schedules
- Debug training instabilities (NaN loss, divergence)
- Compare optimizer performance

**Expertise**:
- Deep understanding of Muon optimizer
- Knowledge of curriculum learning
- Experience with mixed precision training
- Familiarity with distributed training (DDP, FSDP)

---

### 2. Model Engineer 🧠

**Role**: Implement and optimize model architectures

**Responsibilities**:
- Implement GPT architecture components
- Optimize model efficiency (memory, compute)
- Add new model features (MTP, skip connections)
- Ensure gradient flow and numerical stability
- Profile model performance

**Key Files**:
- `nanogpt_speedrun/models/gpt.py`
- `nanogpt_speedrun/models/components.py`
- `nanogpt_speedrun/models/rope.py`

**Common Tasks**:
- Implement new attention mechanisms
- Add positional encoding variants
- Optimize memory usage
- Debug gradient flow issues
- Verify parameter counts

**Expertise**:
- Transformer architecture internals
- RoPE and positional encodings
- Attention mechanisms (Flash Attention, QK-norm)
- PyTorch model optimization
- Numerical stability

---

### 3. Optimizer Specialist ⚡

**Role**: Implement and tune optimization algorithms

**Responsibilities**:
- Implement Muon and NorMuon optimizers
- Tune orthogonalization iterations
- Design learning rate schedules
- Debug optimizer numerical issues
- Validate orthogonality constraints

**Key Files**:
- `nanogpt_speedrun/optimizers/muon.py`
- `nanogpt_speedrun/optimizers/normuon.py` (to implement)
- `nanogpt_speedrun/optimizers/schedulers.py`

**Common Tasks**:
- Verify Newton-Schulz convergence
- Implement new orthogonalization methods
- Tune momentum and weight decay
- Compare optimizer variants
- Monitor orthogonality errors

**Expertise**:
- Matrix orthogonalization algorithms
- Momentum-based optimization
- Learning rate scheduling
- Numerical linear algebra
- Optimizer theory

---

### 4. Data Engineer 📊

**Role**: Manage data pipeline and preprocessing

**Responsibilities**:
- Implement efficient data loaders
- Manage dataset downloads and preprocessing
- Optimize data throughput
- Handle distributed data loading
- Debug data pipeline issues

**Key Files**:
- `nanogpt_speedrun/data/fineweb.py`
- `nanogpt_speedrun/data/tokenizer.py`
- `scripts/download_fineweb.py`

**Common Tasks**:
- Download and preprocess FineWeb
- Optimize dataloader performance
- Implement new dataset loaders
- Debug data loading bottlenecks
- Verify data quality

**Expertise**:
- Memory-mapped file I/O
- Efficient tokenization
- Distributed data sampling
- Dataset sharding
- Prefetching and caching

---

### 5. Performance Engineer 🚀

**Role**: Optimize training speed and efficiency

**Responsibilities**:
- Profile training bottlenecks
- Implement custom CUDA/Triton kernels
- Optimize GPU utilization
- Reduce memory footprint
- Benchmark performance improvements

**Key Files**:
- `nanogpt_speedrun/kernels/` (to implement)
- `nanogpt_speedrun/training/mixed_precision.py`
- Performance profiling scripts

**Common Tasks**:
- Profile training steps
- Implement fused kernels (Linear-ReLU², XXT)
- Optimize attention operations
- Tune compilation settings
- Benchmark against baselines

**Expertise**:
- CUDA and Triton programming
- GPU memory hierarchy
- Kernel fusion techniques
- PyTorch compilation (torch.compile)
- Performance profiling tools

---

### 6. Distributed Systems Engineer 🌐

**Role**: Scale training across multiple GPUs/nodes

**Responsibilities**:
- Implement distributed training (DDP, FSDP)
- Optimize gradient communication
- Handle multi-node synchronization
- Debug distributed training issues
- Ensure linear scaling

**Key Files**:
- `nanogpt_speedrun/training/distributed.py`
- `scripts/train.py` (distributed logic)

**Common Tasks**:
- Setup DDP/FSDP wrappers
- Optimize all-reduce communication
- Debug NCCL errors
- Verify gradient consistency
- Benchmark multi-GPU speedup

**Expertise**:
- PyTorch distributed (DDP, FSDP, RPC)
- NCCL backend configuration
- Gradient bucketing and compression
- Multi-node networking
- Distributed debugging

---

### 7. Testing & Validation Engineer ✅

**Role**: Ensure code correctness and reliability

**Responsibilities**:
- Write unit and integration tests
- Validate model outputs
- Verify numerical correctness
- Debug failing tests
- Ensure reproducibility

**Key Files**:
- `tests/test_models.py`
- `tests/test_optimizers.py`
- `tests/test_data.py` (to implement)

**Common Tasks**:
- Write tests for new features
- Debug test failures
- Verify gradient computations
- Check orthogonality constraints
- Validate checkpoint compatibility

**Expertise**:
- Pytest framework
- Numerical testing (tolerances, stability)
- Mocking and fixtures
- Property-based testing
- Continuous integration

---

### 8. Evaluation & Analysis Engineer 📈

**Role**: Evaluate trained models and analyze results

**Responsibilities**:
- Implement evaluation metrics
- Analyze training curves
- Compare model variants
- Generate benchmark reports
- Validate statistical significance

**Key Files**:
- `scripts/evaluate.py`
- `nanogpt_speedrun/evaluation/` (to expand)
- Analysis notebooks

**Common Tasks**:
- Evaluate checkpoints
- Compute perplexity and loss
- Generate convergence plots
- Compare optimizer variants
- Statistical validation

**Expertise**:
- Language model evaluation metrics
- Statistical analysis (bootstrap, CI)
- Visualization (matplotlib, wandb)
- Benchmark design
- Experiment tracking

---

### 9. DevOps & Infrastructure Engineer 🛠️

**Role**: Manage project infrastructure and deployment

**Responsibilities**:
- Setup development environment
- Manage dependencies
- Configure logging and monitoring
- Setup experiment tracking
- Automate common tasks

**Key Files**:
- `setup.py`
- `requirements.txt`
- `Makefile`
- `.claude/skills/`

**Common Tasks**:
- Setup new environments
- Update dependencies
- Configure W&B logging
- Create automation scripts
- Debug environment issues

**Expertise**:
- Python packaging
- Virtual environments
- Logging frameworks
- Experiment tracking (W&B, tensorboard)
- CI/CD pipelines

---

### 10. Documentation Engineer 📚

**Role**: Maintain comprehensive documentation

**Responsibilities**:
- Write technical documentation
- Create usage guides
- Document API and configs
- Update troubleshooting guides
- Maintain continuity records

**Key Files**:
- All `.md` files
- `.claude/Continuity.md`
- Docstrings in code

**Common Tasks**:
- Update documentation
- Write usage examples
- Document new features
- Create troubleshooting entries
- Maintain changelog

**Expertise**:
- Technical writing
- Markdown formatting
- API documentation
- Tutorial design
- Knowledge management

---

## Agent Collaboration Patterns

### Pattern 1: New Feature Implementation

**Flow**: Documentation → Model → Training → Testing → Evaluation

1. **Documentation Engineer**: Define requirements
2. **Model Engineer**: Implement architecture changes
3. **Training Architect**: Update training pipeline
4. **Testing Engineer**: Add tests
5. **Evaluation Engineer**: Benchmark results

### Pattern 2: Performance Optimization

**Flow**: Analysis → Profiling → Optimization → Validation

1. **Evaluation Engineer**: Identify bottleneck
2. **Performance Engineer**: Profile and optimize
3. **Testing Engineer**: Verify correctness
4. **Training Architect**: Validate convergence

### Pattern 3: Debugging Issues

**Flow**: Reproduce → Diagnose → Fix → Verify

1. **Training Architect**: Reproduce issue
2. **Relevant Specialist**: Diagnose root cause
3. **Model/Optimizer Engineer**: Implement fix
4. **Testing Engineer**: Add regression test

### Pattern 4: Scaling to Multi-GPU

**Flow**: Single GPU → Distributed → Optimize → Validate

1. **Training Architect**: Baseline single GPU
2. **Distributed Engineer**: Implement DDP
3. **Performance Engineer**: Optimize communication
4. **Evaluation Engineer**: Verify convergence

---

## Agent Expertise Matrix

| Agent | PyTorch | CUDA/Triton | Distributed | Testing | Math |
|-------|---------|-------------|-------------|---------|------|
| Training Architect | ★★★★☆ | ★★☆☆☆ | ★★★☆☆ | ★★★☆☆ | ★★★☆☆ |
| Model Engineer | ★★★★★ | ★★★☆☆ | ★★☆☆☆ | ★★★★☆ | ★★★★☆ |
| Optimizer Specialist | ★★★★☆ | ★★☆☆☆ | ★★☆☆☆ | ★★★★☆ | ★★★★★ |
| Data Engineer | ★★★★☆ | ★☆☆☆☆ | ★★★★☆ | ★★★☆☆ | ★★☆☆☆ |
| Performance Engineer | ★★★★★ | ★★★★★ | ★★★☆☆ | ★★★☆☆ | ★★★☆☆ |
| Distributed Engineer | ★★★★☆ | ★★☆☆☆ | ★★★★★ | ★★★☆☆ | ★★☆☆☆ |
| Testing Engineer | ★★★★☆ | ★☆☆☆☆ | ★★☆☆☆ | ★★★★★ | ★★★☆☆ |
| Evaluation Engineer | ★★★☆☆ | ★☆☆☆☆ | ★★☆☆☆ | ★★★☆☆ | ★★★★☆ |
| DevOps Engineer | ★★★☆☆ | ★☆☆☆☆ | ★★★☆☆ | ★★★☆☆ | ★☆☆☆☆ |
| Documentation Engineer | ★★☆☆☆ | ★☆☆☆☆ | ★☆☆☆☆ | ★★☆☆☆ | ★★☆☆☆ |

---

## Current Agent Assignments

### Active Phases

**Phase 1-5 (Complete)**:
- Model Engineer ✅
- Optimizer Specialist ✅
- Data Engineer ✅
- Training Architect ✅
- Testing Engineer ✅
- Documentation Engineer ✅

**Phase 6-8 (Next)**:
- Distributed Engineer (multi-GPU testing)
- Optimizer Specialist (NorMuon implementation)
- Training Architect (multi-stage schedule)

**Phase 9-11 (Future)**:
- Performance Engineer (custom kernels)
- Evaluation Engineer (statistical validation)
- Model Engineer (324M optimizations)

---

## Agent Communication

### Context Sharing

Each agent should maintain awareness of:
- **Current Phase**: What's being worked on
- **Recent Changes**: Updates from other agents
- **Known Issues**: Active bugs or limitations
- **Next Steps**: Upcoming work

Reference `.claude/Continuity.md` for project-wide context.

### Handoff Protocol

When passing work between agents:

1. **Document State**: Update Continuity.md with current status
2. **Highlight Issues**: Note any blockers or concerns
3. **Provide Context**: Link to relevant files and discussions
4. **Set Expectations**: Clarify what needs to be done

### Decision Making

**Agent-Level**: Individual agents can make implementation decisions
**Cross-Agent**: Architectural changes require documentation in Continuity.md
**Project-Level**: Major direction changes update this Agent.md

---

## Agent Activation

To activate an agent for a task:

```
I need the [Agent Name] to [specific task].

Context:
- Current status: [brief status]
- Files involved: [list files]
- Expected outcome: [what should result]
- Constraints: [any limitations]

Reference: .claude/Agent.md and .claude/Continuity.md
```

Example:
```
I need the Optimizer Specialist to implement NorMuon.

Context:
- Current status: Basic Muon working, config exists
- Files involved: nanogpt_speedrun/optimizers/normuon.py (new)
- Expected outcome: Hybrid Muon+Adam with separate LRs
- Constraints: Must match speedrun paper implementation

Reference: .claude/Agent.md and .claude/Continuity.md
```

---

## Adding New Agents

To add a new agent role:

1. Define role and responsibilities
2. Specify key files and expertise
3. Add to expertise matrix
4. Update collaboration patterns
5. Document in this file

---

**Maintained by**: Documentation Engineer
**Version**: 1.0
**Next Review**: After Phase 6 completion
