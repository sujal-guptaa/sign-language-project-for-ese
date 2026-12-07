# Agents: Sign Platform

Start here when handing this repo to an AI. Product context lives in the brief; Cursor conventions live under `.cursor/`.

## Read first

1. [`AGENT_BRIEF.md`](AGENT_BRIEF.md) (same content as [`docs/AGENT_BRIEF.md`](docs/AGENT_BRIEF.md))
2. [`docs/architecture/module-boundaries.md`](docs/architecture/module-boundaries.md)
3. Project Cursor rules in [`.cursor/rules/`](.cursor/rules/)

## Where shared AI guidance lives

| Kind | Location | When to use |
|------|----------|-------------|
| **Rules** (always-on or file-scoped guidance) | `.cursor/rules/*.mdc` | Conventions the agent should follow while editing |
| **Hooks** (event scripts / prompt checks) | `.cursor/hooks.json` + `.cursor/hooks/*` | Gate, audit, or follow up on agent events |
| **Brief / architecture** | `AGENT_BRIEF.md`, `docs/` | Product intent, ADRs, module map — not duplicated into rules |

How to add either: [`.cursor/rules/README.md`](.cursor/rules/README.md) and [`.cursor/hooks/README.md`](.cursor/hooks/README.md). Human process notes also in [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Domain guardrails (pending)

Product-specific guardrails are **not** invented here yet. When the owner supplies them, put them in [`.cursor/rules/domain-guardrails.mdc`](.cursor/rules/domain-guardrails.mdc) (and optional hooks if enforcement must be automated). Until then, follow the overview rule and module boundaries only.
