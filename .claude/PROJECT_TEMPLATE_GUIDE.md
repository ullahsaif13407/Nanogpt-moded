# Project Template Guide

## Rule: Always Start with Agent.md and Continuity.md

**For ANY new project, create these files FIRST:**

1. `.claude/Agent.md` - Define agent roles and responsibilities
2. `.claude/Continuity.md` - Track project state and context
3. `.claude/skills/` - Create skills for common tasks

This ensures:
- Clear role definition from the start
- Continuous context preservation
- Efficient collaboration across sessions
- Knowledge preservation and handoffs

---

## Quick Start Template

### Step 1: Create Directory Structure

```bash
mkdir -p .claude/skills
touch .claude/Agent.md
touch .claude/Continuity.md
```

### Step 2: Initialize Agent.md

Use this template:

```markdown
# Agent Roles - [Project Name]

## Overview

This document defines the specialized agent roles for [Project Name]. Each agent has specific responsibilities and expertise areas.

**Last Updated**: [DATE]
**Project Phase**: [CURRENT_PHASE]

---

## Agent Types

### 1. [Agent Role Name] [Emoji]

**Role**: [Brief role description]

**Responsibilities**:
- [Responsibility 1]
- [Responsibility 2]
- [Responsibility 3]

**Key Files**:
- `[file_path_1]`
- `[file_path_2]`

**Common Tasks**:
- [Task 1]
- [Task 2]

**Expertise**:
- [Skill 1]
- [Skill 2]

---

[Repeat for each agent type...]

## Agent Collaboration Patterns

[Document common workflows]

## Agent Expertise Matrix

| Agent | [Skill 1] | [Skill 2] | [Skill 3] |
|-------|-----------|-----------|-----------|
| [Agent 1] | ★★★★★ | ★★★☆☆ | ★★☆☆☆ |

---

**Maintained by**: [Primary Maintainer]
**Version**: 1.0
```

### Step 3: Initialize Continuity.md

Use this template:

```markdown
# Project Continuity - [Project Name]

## Purpose

This document maintains continuous context for [Project Name]. It tracks decisions, progress, blockers, and provides context for future work sessions.

**Last Updated**: [DATE]
**Project Status**: [STATUS]
**Next Milestone**: [MILESTONE]

---

## Project Quick Facts

| Property | Value |
|----------|-------|
| **Project Name** | [NAME] |
| **Location** | [PATH] |
| **Goal** | [PRIMARY_GOAL] |
| **Status** | [COMPLETION_%] |
| **Tech Stack** | [TECHNOLOGIES] |

---

## Current State ([DATE])

### ✅ What's Working

- ✅ [Feature 1]
- ✅ [Feature 2]

### ⏳ In Progress / Next Up

- ⏳ [Task 1]
- ⏳ [Task 2]

### ❌ Known Issues / Blockers

- None currently

---

## Implementation History

### Session 1: [Description] ([DATE])

**Duration**: [HOURS]

**Completed**:
- [Item 1]
- [Item 2]

**Key Decisions**:
1. [Decision 1]: [Rationale]
2. [Decision 2]: [Rationale]

---

## Key Technical Decisions

### 1. [Decision Name]

**Decision**: [What was decided]

**Rationale**:
- [Reason 1]
- [Reason 2]

**Implementation**: [Where implemented]

**Alternative Considered**: [What else was considered]

---

## Open Questions & Future Directions

### Questions to Resolve

1. **[Question 1]**: [Description]
   - **Status**: [STATUS]
   - **Blocker**: [BLOCKER]
   - **Plan**: [PLAN]

---

## Communication Log

### Session 1 ([DATE])

**Participants**: [PEOPLE]

**Topic**: [TOPIC]

**Outcomes**:
- [Outcome 1]
- [Outcome 2]

**Next Steps**:
- [Step 1]
- [Step 2]

---

## Change Log

### Version 1.0 ([DATE]) - Initial Release

**Added**:
- [Feature 1]
- [Feature 2]

---

**Maintained By**: All Agents
**Version**: 1.0
```

### Step 4: Create Skills

For each common task, create a skill file in `.claude/skills/`:

```markdown
# Skill: [Task Name]

[Brief description of what this skill does]

## Usage

\```
/[skill_name] [options]
\```

## Description

[Detailed description]

## Parameters

- `--param1` - [Description]
- `--param2` - [Description]

## Examples

### [Example 1 Name]
\```bash
[command]
\```

### [Example 2 Name]
\```bash
[command]
\```

## What It Does

1. **[Step 1]**
   - [Details]

2. **[Step 2]**
   - [Details]

## Expected Output

\```
[Sample output]
\```

## Troubleshooting

### [Issue 1]
- **Symptom**: [Description]
- **Cause**: [Root cause]
- **Fix**: [Solution]

## Related Skills

- `/[other_skill]` - [Description]

## Agent Context

**Primary Agent**: [Agent Name]
**Supporting Agents**: [Other Agents]

## References

- [File or documentation]
```

---

## Common Agent Roles (Copy/Adapt)

### Software Engineering Projects

1. **System Architect** 🏗️ - Design system architecture
2. **Backend Engineer** ⚙️ - Implement server-side logic
3. **Frontend Engineer** 🎨 - Build user interfaces
4. **DevOps Engineer** 🛠️ - Infrastructure and deployment
5. **Testing Engineer** ✅ - Quality assurance
6. **Documentation Engineer** 📚 - Maintain documentation

### Machine Learning Projects

1. **Model Engineer** 🧠 - Design and implement models
2. **Data Engineer** 📊 - Data pipeline and preprocessing
3. **Training Architect** 🏗️ - Training infrastructure
4. **Optimizer Specialist** ⚡ - Optimization algorithms
5. **Evaluation Engineer** 📈 - Metrics and analysis
6. **Performance Engineer** 🚀 - Speed and efficiency

### Research Projects

1. **Research Lead** 🔬 - Guide research direction
2. **Experiment Designer** 📋 - Design experiments
3. **Implementation Engineer** 💻 - Implement methods
4. **Analysis Engineer** 📊 - Analyze results
5. **Paper Writer** ✍️ - Write publications
6. **Documentation Engineer** 📚 - Document findings

---

## Common Skills (Copy/Adapt)

### Development Skills

- `/build` - Build the project
- `/test` - Run tests
- `/debug` - Debug issues
- `/deploy` - Deploy to production
- `/docs` - Generate documentation

### ML/AI Skills

- `/train` - Train model
- `/evaluate` - Evaluate model
- `/debug` - Debug training
- `/data` - Manage datasets
- `/tune` - Hyperparameter tuning

### Research Skills

- `/experiment` - Run experiment
- `/analyze` - Analyze results
- `/plot` - Generate plots
- `/report` - Generate report
- `/replicate` - Replicate results

---

## Best Practices

### 1. Start Small, Expand

Begin with:
- 3-5 core agent roles
- 3-5 essential skills
- Basic continuity tracking

Add more as project grows.

### 2. Update After Each Session

**Always update at end of session**:
- Current state (what's working)
- Next steps (what's coming)
- New decisions (what was decided)
- Issues encountered

### 3. Reference in Prompts

When asking for help:
```
I need the [Agent Name] to [task].

Context from .claude/Continuity.md:
- Current status: [brief status]
- Recent changes: [what changed]
- Known issues: [any blockers]

Reference: .claude/Agent.md and .claude/Continuity.md
```

### 4. Keep Agent.md Stable

**Update rarely**:
- When adding new agent types
- When roles significantly change
- When project structure changes

**Don't update**:
- For minor tweaks
- For temporary changes
- During experiments

### 5. Keep Continuity.md Current

**Update frequently**:
- After each work session
- When making key decisions
- When hitting blockers
- When completing milestones

**Include**:
- What was done
- Why it was done that way
- What was learned
- What's next

---

## Example Projects

### Web Application

```
.claude/
├── Agent.md
│   ├── Frontend Engineer
│   ├── Backend Engineer
│   ├── Database Engineer
│   ├── DevOps Engineer
│   └── Testing Engineer
├── Continuity.md
└── skills/
    ├── dev.md        # Start dev server
    ├── test.md       # Run tests
    ├── build.md      # Build for production
    ├── deploy.md     # Deploy application
    └── debug.md      # Debug issues
```

### Data Pipeline

```
.claude/
├── Agent.md
│   ├── Pipeline Architect
│   ├── Data Engineer
│   ├── ETL Specialist
│   ├── Quality Engineer
│   └── DevOps Engineer
├── Continuity.md
└── skills/
    ├── ingest.md     # Ingest data
    ├── transform.md  # Transform data
    ├── validate.md   # Validate quality
    ├── monitor.md    # Monitor pipeline
    └── debug.md      # Debug issues
```

### Research Project

```
.claude/
├── Agent.md
│   ├── Research Lead
│   ├── Experiment Designer
│   ├── Implementation Engineer
│   ├── Analysis Engineer
│   └── Paper Writer
├── Continuity.md
└── skills/
    ├── experiment.md # Run experiment
    ├── analyze.md    # Analyze results
    ├── plot.md       # Generate plots
    ├── replicate.md  # Replicate results
    └── write.md      # Write sections
```

---

## Checklist for New Projects

### Initial Setup

- [ ] Create `.claude/` directory
- [ ] Create `Agent.md` with roles
- [ ] Create `Continuity.md` with template
- [ ] Create `.claude/skills/` directory
- [ ] Add 3-5 essential skills
- [ ] Document project quick facts
- [ ] Define initial agents (3-5)

### First Session

- [ ] Document initial implementation
- [ ] Record key decisions
- [ ] Note what works
- [ ] Identify blockers
- [ ] Plan next steps
- [ ] Update Continuity.md

### Ongoing

- [ ] Update Continuity.md after each session
- [ ] Add new skills as needed
- [ ] Expand agent roles when necessary
- [ ] Document all major decisions
- [ ] Keep known issues updated
- [ ] Track milestones

### Before Handoff

- [ ] Review Agent.md for accuracy
- [ ] Update Continuity.md with current state
- [ ] Document all known issues
- [ ] List next priority tasks
- [ ] Include context for decisions
- [ ] Add references to key files

---

## Benefits

### For Solo Development

- **Context preservation** across sessions
- **Decision tracking** for future reference
- **Task organization** with clear next steps
- **Knowledge capture** for your future self

### For Team Collaboration

- **Role clarity** for each contributor
- **Knowledge transfer** between team members
- **Consistent context** across conversations
- **Efficient onboarding** for new contributors

### For AI Assistance

- **Specialized agents** for better responses
- **Continuous context** across sessions
- **Clear responsibilities** for each agent
- **Efficient skills** for common tasks

---

## Example Session Flow

### Starting a Session

1. **Read Continuity.md**
   - Check current state
   - Review recent changes
   - Note known issues

2. **Check Agent.md**
   - Identify relevant agent
   - Review responsibilities

3. **Plan Work**
   - Decide what to work on
   - Review related skills

### During Session

4. **Work on Task**
   - Reference agent expertise
   - Use relevant skills
   - Document decisions

### Ending Session

5. **Update Continuity.md**
   - Log what was done
   - Record decisions made
   - Note any issues
   - Plan next steps

6. **Update Agent.md** (if needed)
   - Add new roles
   - Update responsibilities
   - Add skills

---

## Template Files

See the NanoGPT Speedrun project for complete examples:
- `.claude/Agent.md` - 10 specialized agents
- `.claude/Continuity.md` - Full project context
- `.claude/skills/` - 5 comprehensive skills

Copy and adapt these for your projects!

---

## Version History

**v1.0** (2025-02-02): Initial template guide created based on NanoGPT Speedrun

---

**Remember**: The goal is continuous context and efficient collaboration. Start simple, expand as needed, and always update after each session!
