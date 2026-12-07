#!/usr/bin/env python3
"""sessionStart — remind the agent of owner permission guardrails."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_common import emit, read_stdin_json  # noqa: E402

_ = read_stdin_json()
emit(
    {
        "additional_context": (
            "SIGN PLATFORM GUARDRAILS: Ask the user before any shell, git, delete, "
            "code edit, MCP call, subagent, or path outside this workspace. "
            "Project hooks enforce ask/deny where Cursor supports it. "
            "See .cursor/rules/owner-permission-guardrails.mdc."
        )
    }
)
raise SystemExit(0)
