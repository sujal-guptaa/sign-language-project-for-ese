# Cursor rules (Sign Platform)

Persistent agent guidance. Checked into the repo so any AI (or human) can find and extend it.

## Layout

```
.cursor/rules/
  sign-platform-overview.mdc   # always on — thin orientation
  domain-guardrails.mdc        # always on — fill when owner supplies content
  *.mdc                        # add focused rules here
```

## Add a rule

1. Create `.cursor/rules/<name>.mdc` with YAML frontmatter + markdown body.
2. Prefer **one concern per file**, under ~50 lines.
3. Choose scope:
   - `alwaysApply: true` — every session (overview, hard house rules)
   - `globs: <pattern>` + `alwaysApply: false` — when matching files are in play (e.g. `backend/**/*.java`, `web/**/*.ts`)
4. Point at existing docs (`AGENT_BRIEF.md`, ADRs, module-boundaries) instead of pasting long copies.
5. Domain / product policy the owner has not written yet → extend `domain-guardrails.mdc` (or split a new always-apply / glob rule once content exists).

Frontmatter shape:

```markdown
---
description: Short label for the rule picker
globs: backend/**/*.java
alwaysApply: false
---

# Title

Actionable guidance…
```

## Rules vs hooks

- **Rule**: text the agent should follow.
- **Hook**: script or prompt that runs on an agent event (see `../hooks/README.md`).
