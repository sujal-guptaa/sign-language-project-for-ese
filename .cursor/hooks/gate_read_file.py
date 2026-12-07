#!/usr/bin/env python3
"""beforeReadFile / beforeTabFileRead — deny reads outside the workspace."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_common import (  # noqa: E402
    emit,
    load_local_allow,
    path_inside_workspace,
    read_stdin_json,
    workspace_roots,
)

data = read_stdin_json()
roots = workspace_roots(data)
allow = load_local_allow()
file_path = str(data.get("file_path") or "")

if path_inside_workspace(file_path, roots) or allow["allow_outside_workspace"]:
    emit({"permission": "allow"})
else:
    emit(
        {
            "permission": "deny",
            "user_message": (
                "Blocked read outside the Sign Platform project folder (guardrail #5):\n"
                f"{file_path}"
            ),
        }
    )
raise SystemExit(0)
