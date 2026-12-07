#!/usr/bin/env python3
"""afterFileEdit — cannot undo; inject a reminder if an edit landed."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_common import emit, read_stdin_json  # noqa: E402

data = read_stdin_json()
path = str(data.get("file_path") or "(unknown)")
emit(
    {
        "additional_context": (
            f"Edit applied to {path}. Remember guardrail #4: only continue editing if the "
            "user already permitted code changes. If unclear, stop and ask."
        )
    }
)
raise SystemExit(0)
