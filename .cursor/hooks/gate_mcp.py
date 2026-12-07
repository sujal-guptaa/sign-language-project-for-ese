#!/usr/bin/env python3
"""beforeMCPExecution — require Cursor approval for MCP tools."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_common import emit, load_local_allow, read_stdin_json  # noqa: E402

data = read_stdin_json()
allow = load_local_allow()
tool = str(data.get("tool_name") or "unknown")
server = str(data.get("mcp_server_name") or "unknown")

if allow["allow_mcp_auto"]:
    emit({"permission": "allow"})
else:
    emit(
        {
            "permission": "ask",
            "user_message": (
                f"MCP call requires your permission (guardrail #1): {server}/{tool}"
            ),
            "agent_message": (
                "MCP tools need user permission. Ask before retrying or using another MCP path."
            ),
        }
    )
raise SystemExit(0)
