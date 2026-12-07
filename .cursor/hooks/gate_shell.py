#!/usr/bin/env python3
"""beforeShellExecution — require Cursor approval; harden git/delete/out-of-workspace."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_common import (  # noqa: E402
    command_looks_like_delete,
    command_looks_like_git,
    command_references_outside_workspace,
    emit,
    load_local_allow,
    read_stdin_json,
    workspace_roots,
)

data = read_stdin_json()
command = str(data.get("command") or "")
roots = workspace_roots(data)
allow = load_local_allow()

outside = command_references_outside_workspace(command, roots)
is_git = command_looks_like_git(command)
is_delete = command_looks_like_delete(command)

# Hard deny out-of-workspace unless local override (owner flipped allow file).
if outside and not allow["allow_outside_workspace"]:
    emit(
        {
            "permission": "deny",
            "user_message": (
                "Blocked: shell command appears to leave the Sign Platform project folder. "
                "Grant permission in chat, or set allow_outside_workspace in "
                ".cursor/hooks/local-allow.json if you truly need this."
            ),
            "agent_message": (
                "Guardrail #5: do not access paths outside the project without explicit "
                "user permission. Ask the user; do not retry workarounds."
            ),
        }
    )
    raise SystemExit(0)

# Git: ask unless local auto-allow (still prefer ask by default).
if is_git and not allow["allow_git"]:
    emit(
        {
            "permission": "ask",
            "user_message": (
                "Git action requires your permission (Sign Platform guardrail #2).\n"
                f"Command: {command}"
            ),
            "agent_message": (
                "Git is blocked until the user approves. Do not run git without explicit permission."
            ),
        }
    )
    raise SystemExit(0)

if is_delete and not allow["allow_deletes"]:
    emit(
        {
            "permission": "ask",
            "user_message": (
                "Delete/remove command requires your permission (guardrail #3).\n"
                f"Command: {command}"
            ),
            "agent_message": (
                "File/directory deletion needs explicit user permission. Ask first; do not bypass."
            ),
        }
    )
    raise SystemExit(0)

# Default: every other shell command still needs UI approval (guardrail #1).
if allow["allow_shell_auto"]:
    emit({"permission": "allow"})
else:
    emit(
        {
            "permission": "ask",
            "user_message": (
                "Shell command requires your permission (Sign Platform guardrail #1).\n"
                f"Command: {command}"
            ),
            "agent_message": (
                "Do not execute shell without user permission. Wait for approval or ask in chat."
            ),
        }
    )
raise SystemExit(0)
