"""Dependency-free reader for the small mapping/scalar YAML configs in models/."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _scalar(value: str) -> Any:
    value = value.strip()
    if value.lower() in {"null", "none", "~"}:
        return None
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    if value.startswith(("'", '"')) and value.endswith(("'", '"')):
        return value[1:-1]
    try:
        return float(value) if any(char in value for char in ".eE") else int(value)
    except ValueError:
        return value


def load_yaml_config(path: Path) -> dict[str, Any]:
    """Read JSON (a YAML subset) or nested mappings with inline scalar lists."""
    text = path.read_text(encoding="utf-8-sig")
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass

    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        indent = len(line) - len(line.lstrip())
        key, raw = stripped.split(":", 1)
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        raw = raw.strip()
        if not raw:
            nested: dict[str, Any] = {}
            parent[key] = nested
            stack.append((indent, nested))
        elif raw.startswith("[") and raw.endswith("]"):
            parent[key] = [_scalar(part) for part in raw[1:-1].split(",") if part.strip()]
        else:
            parent[key] = _scalar(raw)
    if not root:
        raise ValueError(f"Could not parse YAML configuration: {path}")
    return root
