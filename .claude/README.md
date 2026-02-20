# Claude Skills & Project Context

This directory contains the Claude skills system and project context files for continuous, efficient collaboration.

## Files

### Core Context Files

#### [Agent.md](Agent.md) 🎭
Defines 10 specialized agent roles for the project:
- Training Architect 🏗️
- Model Engineer 🧠
- Optimizer Specialist ⚡
- Data Engineer 📊
- Performance Engineer 🚀
- Distributed Systems Engineer 🌐
- Testing & Validation Engineer ✅
- Evaluation & Analysis Engineer 📈
- DevOps & Infrastructure Engineer 🛠️
- Documentation Engineer 📚

Each agent has specific responsibilities, expertise, and key files they work with.

#### [Continuity.md](Continuity.md) 📝
Tracks project state, decisions, and context over time:
- Current state (what's working)
- Implementation history
- Key technical decisions
- Open questions and blockers
- Communication log
- Change log

**Update after every session!**

### Skills

#### [train.md](skills/train.md)
Train the model with specified configuration.
```bash
python scripts/train.py --config configs/model_124M.yaml --num_gpus 1
```

#### [evaluate.md](skills/evaluate.md)
Evaluate trained checkpoints.
```bash
python scripts/evaluate.py --checkpoint path/to/checkpoint.pt
```

#### [debug.md](skills/debug.md)
Debug training issues (NaN loss, OOM, slow training, etc.).

#### [test.md](skills/test.md)
Run unit tests and validation.
```bash
pytest tests/ -v
```

#### [data.md](skills/data.md)
Manage datasets (download, validate, info).
```bash
python scripts/download_fineweb.py --num_tokens 10B
```

### Templates

#### [PROJECT_TEMPLATE_GUIDE.md](PROJECT_TEMPLATE_GUIDE.md) 📋
**IMPORTANT**: Template for creating Agent.md and Continuity.md for ANY new project.

This establishes the **rule**: Always start new projects by creating:
1. `.claude/Agent.md` - Define agent roles
2. `.claude/Continuity.md` - Track project context
3. `.claude/skills/` - Create task skills

## Usage

### Starting a New Session

1. **Read [Continuity.md](Continuity.md)**
   - Check current state
   - Review recent changes
   - Note known issues

2. **Identify Relevant Agent**
   - Check [Agent.md](Agent.md)
   - Find agent for your task

3. **Use Skills**
   - Browse `skills/` directory
   - Reference relevant skill docs

### During Session

- Reference agent expertise
- Use skills for common tasks
- Document decisions as you go

### Ending Session

**Always update [Continuity.md](Continuity.md)**:
- What was completed
- Decisions made
- Issues encountered
- Next steps

## Quick Reference

### Agent Selection

| Task | Agent |
|------|-------|
| Train model | Training Architect |
| Implement model | Model Engineer |
| Optimize training | Optimizer Specialist |
| Fix data issues | Data Engineer |
| Speed up training | Performance Engineer |
| Multi-GPU setup | Distributed Engineer |
| Write tests | Testing Engineer |
| Evaluate results | Evaluation Engineer |
| Setup environment | DevOps Engineer |
| Write documentation | Documentation Engineer |

### Common Skills

| Skill | Command |
|-------|---------|
| Train | `python scripts/train.py --config configs/model_124M.yaml` |
| Evaluate | `python scripts/evaluate.py --checkpoint path/to/ckpt` |
| Test | `pytest tests/ -v` |
| Data | `python scripts/download_fineweb.py --num_tokens 10B` |
| Debug | See [debug.md](skills/debug.md) for diagnostics |

## Best Practices

### 1. Always Read Continuity First
Before starting work, read [Continuity.md](Continuity.md) to get up to speed.

### 2. Update Continuity After Each Session
Document what was done, decisions made, and next steps.

### 3. Reference Agent Expertise
Check [Agent.md](Agent.md) to understand agent responsibilities.

### 4. Use Skills for Common Tasks
Don't reinvent the wheel - use documented skills.

### 5. Document Decisions
Add major decisions to [Continuity.md](Continuity.md).

## For New Projects

**Use [PROJECT_TEMPLATE_GUIDE.md](PROJECT_TEMPLATE_GUIDE.md)** to set up this system for any new project!

This ensures:
- Clear role definition
- Continuous context
- Efficient collaboration
- Knowledge preservation

## Benefits

### Context Preservation
Never lose track of what was done and why.

### Efficient Collaboration
Clear roles and responsibilities for each agent.

### Knowledge Transfer
Easy handoffs between sessions and contributors.

### Task Organization
Skills provide templates for common tasks.

## Example: Training Workflow

1. **Read Context**
   ```
   Read .claude/Continuity.md to check current state
   ```

2. **Activate Agent**
   ```
   Activate Training Architect (see .claude/Agent.md)
   ```

3. **Use Skill**
   ```
   Follow .claude/skills/train.md
   python scripts/train.py --config configs/model_124M.yaml --num_gpus 1
   ```

4. **Monitor**
   ```
   Watch loss, throughput, GPU utilization
   ```

5. **Update Context**
   ```
   Update .claude/Continuity.md with results
   ```

## Structure

```
.claude/
├── README.md                      # This file
├── Agent.md                       # Agent roles and responsibilities
├── Continuity.md                  # Project state and context
├── PROJECT_TEMPLATE_GUIDE.md      # Template for new projects
└── skills/                        # Task skills
    ├── train.md                   # Training skill
    ├── evaluate.md                # Evaluation skill
    ├── debug.md                   # Debugging skill
    ├── test.md                    # Testing skill
    └── data.md                    # Data management skill
```

## Maintenance

### Regular Updates
- **Continuity.md**: After every session
- **Agent.md**: When roles change significantly
- **Skills**: When procedures change

### Review Schedule
- **Weekly**: Check Continuity.md is current
- **Monthly**: Review Agent.md for accuracy
- **Quarterly**: Update skills with learnings

## Questions?

1. Check [Agent.md](Agent.md) for agent responsibilities
2. Check [Continuity.md](Continuity.md) for project context
3. Check `skills/` for task procedures
4. Check [PROJECT_TEMPLATE_GUIDE.md](PROJECT_TEMPLATE_GUIDE.md) for templates

---

**Version**: 1.0
**Last Updated**: 2025-02-02
**Maintained By**: All Agents (primary: Documentation Engineer)
