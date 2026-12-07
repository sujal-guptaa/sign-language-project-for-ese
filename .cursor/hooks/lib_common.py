"""Shared helpers for Sign Platform project hooks."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any


def read_stdin_json() -> dict[str, Any]:
    raw = sys.stdin.read()
    if not raw.strip():
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload))
    sys.stdout.flush()


def workspace_roots(data: dict[str, Any]) -> list[Path]:
    roots = data.get("workspace_roots") or []
    out: list[Path] = []
    for r in roots:
        try:
            out.append(Path(str(r)).resolve())
        except OSError:
            continue
    if out:
        return out
    # Project hooks run from repo root; fall back to cwd / common env.
    for key in ("CURSOR_PROJECT_DIR", "PWD"):
        val = os.environ.get(key)
        if val:
            try:
                out.append(Path(val).resolve())
            except OSError:
                pass
    if not out:
        out.append(Path.cwd().resolve())
    return out


def path_inside_workspace(path_str: str, roots: list[Path]) -> bool:
    if not path_str or not str(path_str).strip():
        return True
    try:
        path = Path(str(path_str)).expanduser()
        if not path.is_absolute():
            # Relative paths are resolved against cwd (project root for project hooks).
            path = (Path.cwd() / path).resolve()
        else:
            path = path.resolve()
    except OSError:
        return False
    for root in roots:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            continue
    return False


_GIT_RE = re.compile(
    r"(?:^|[;&|]\s*|\n\s*|`\s*|\$\(\s*)(?:git|gh)\b",
    re.IGNORECASE,
)
_DELETE_RE = re.compile(
    r"(?:^|[;&|]\s*|\n\s*)(?:rm\b|rmdir\b|unlink\b|shred\b|trash\b|del\s+|Remove-Item\b)",
    re.IGNORECASE,
)
# Absolute paths or home escapes that often mean leaving the project.
_ABS_PATH_RE = re.compile(r"(?:^|[\s\"'=])(/Users/|/home/|/tmp/|/var/|/etc/|~/)([^\s\"']*)")


def command_looks_like_git(command: str) -> bool:
    return bool(_GIT_RE.search(command or ""))


def command_looks_like_delete(command: str) -> bool:
    return bool(_DELETE_RE.search(command or ""))


def command_references_outside_workspace(command: str, roots: list[Path]) -> bool:
    if not command:
        return False
    for match in _ABS_PATH_RE.finditer(command):
        candidate = (match.group(1) + match.group(2)).rstrip("\"'")
        if candidate in ("/tmp", "/tmp/", "/var", "/etc"):
            # Still outside project → treat as outside.
            return True
        if not path_inside_workspace(candidate, roots):
            return True
    # Explicit cd to parent or foreign drive-style paths
    if re.search(r"\bcd\s+\.\.(?:/|$|\s)", command):
        return True
    return False


def load_local_allow() -> dict[str, bool]:
    """Optional operator overrides in .cursor/hooks/local-allow.json (gitignored)."""
    path = Path(__file__).resolve().parent / "local-allow.json"
    defaults = {
        "allow_edits": False,
        "allow_deletes": False,
        "allow_git": False,
        "allow_shell_auto": False,
        "allow_outside_workspace": False,
        "allow_subagents": False,
        "allow_mcp_auto": False,
    }
    if not path.is_file():
        return defaults
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return defaults
        for key in list(defaults):
            if key in data:
                defaults[key] = bool(data[key])
        return defaults
    except (OSError, json.JSONDecodeError):
        return defaults
