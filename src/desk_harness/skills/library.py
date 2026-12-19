"""Load skill descriptions. The files explain tools; they do not encode a task."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_skill_library(path: Path | None) -> dict[str, Any]:
    if path is None:
        # desk_harness/skills/library.py → parents[3] = project root
        root = Path(__file__).resolve().parents[3]
        path = root / "skill_library"
    if not path.exists():
        return {}
    out: dict[str, Any] = {}
    for f in sorted(path.glob("*.yaml")):
        data = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        name = data.get("name") or f.stem
        out[name] = data
    return out
