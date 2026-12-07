#!/usr/bin/env python3
"""subagentStart — block Task/subagents unless local override (ask is treated as deny)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_common import emit, load_local_allow, read_stdin_json  # noqa: E402

_ = read_stdin_json()
allow = load_local_allow()

if allow["allow_subagents"]:
    emit({"permission": "allow"})
else:
    # Cursor treats "ask" as "deny" for subagentStart — hard stop until override or user work alone.
    emit(
        {
            "permission": "deny",
            "user_message": (
                "Subagents are blocked (Sign Platform guardrail #1). "
                "If you want them, say so in chat and set allow_subagents=true in "
                ".cursor/hooks/local-allow.json."
            ),
        }
    )
raise SystemExit(0)
