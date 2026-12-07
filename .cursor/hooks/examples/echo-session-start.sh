#!/usr/bin/env bash
# Example-ready project hook stub (not registered in hooks.json).
# Copy to .cursor/hooks/, chmod +x, then wire under sessionStart (or another event).
# Reads JSON on stdin; writes JSON on stdout. Adjust fields to the target event.
set -euo pipefail

input="$(cat)"

# Optional: inspect "$input" (sessionStart payload) before responding.
# sessionStart commonly returns additional_context for the agent.

printf '%s\n' '{
  "additional_context": "Sign Platform: read AGENT_BRIEF.md and .cursor/rules/ before coding. Domain guardrails are pending in domain-guardrails.mdc."
}'
exit 0
