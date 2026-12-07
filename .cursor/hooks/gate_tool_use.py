#!/usr/bin/env python3
"""preToolUse — deny out-of-workspace paths and require per-operation file approval."""
from __future__ import annotations

import json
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
allow = load_local_allow()
roots = workspace_roots(data)
tool = str(data.get("tool_name") or "")
tool_input = data.get("tool_input") or {}
if isinstance(tool_input, str):
    try:
        tool_input = json.loads(tool_input)
    except json.JSONDecodeError:
        tool_input = {}
if not isinstance(tool_input, dict):
    tool_input = {}

path_keys = (
    "path",
    "file_path",
    "filePath",
    "target_directory",
    "targetDirectory",
    "working_directory",
    "workingDirectory",
)
paths = [str(tool_input[k]) for k in path_keys if tool_input.get(k)]

for p in paths:
    if not path_inside_workspace(p, roots) and not allow["allow_outside_workspace"]:
        emit(
            {
                "permission": "deny",
                "user_message": (
                    f"Blocked: {tool} targets a path outside the project (guardrail #5):\n{p}"
                ),
                "agent_message": (
                    "Stay inside the Sign Platform workspace unless the user explicitly allows "
                    "an outside path. Ask permission; do not bypass."
                ),
            }
        )
        raise SystemExit(0)

if tool in {"Task", "task"} and not allow["allow_subagents"]:
    emit(
        {
            "permission": "deny",
            "user_message": (
                "Blocked subagent/Task (guardrail #1). Approve in chat, then set "
                "allow_subagents=true in .cursor/hooks/local-allow.json if needed."
            ),
            "agent_message": (
                "Do not spawn subagents without user permission. Ask first."
            ),
        }
    )
    raise SystemExit(0)

# File changes always require an approval prompt for this operation. The prompt
# checks that every exact target file and intended change were authorized.
file_change_tools = {
    "Write", "StrReplace", "EditNotebook", "Delete", "DeleteFile",
    "ApplyPatch", "apply_patch", "write_file", "edit_file",
}
if tool in file_change_tools:
    targets = [str(tool_input.get(key)) for key in path_keys if tool_input.get(key)]
    target_text = ", ".join(targets) if targets else "target file not identified"
    emit(
        {
            "permission": "ask",
            "user_message": (
                "Approve this specific file change only after reviewing each target and its intended change.\n"
                f"Tool: {tool}; target(s): {target_text}"
            ),
            "agent_message": (
                "Wait for explicit user approval naming every exact file and intended change. "
                "Do not bundle additional file edits or bypass this prompt."
            ),
        }
    )
    raise SystemExit(0)

# Shell operations remain subject to beforeShellExecution approval.
emit({"permission": "allow"})
raise SystemExit(0)
