from __future__ import annotations

from typing import Any

from desk_harness.perception.grounding.base import Grounder
from desk_harness.perception.grounding.hybrid import HybridGrounder, LegacyColorGrounder


def build_grounder(cfg: dict[str, Any] | None = None) -> Grounder:
    cfg = cfg or {}
    backend = str(cfg.get("backend") or "hybrid").lower()
    if backend in {"hybrid", "open_vocab", "default"}:
        return HybridGrounder()
    if backend in {"legacy_color", "color_plane", "color"}:
        return LegacyColorGrounder()
    if backend == "privileged":
        # Privileged is handled in skills/measure, not here.
        return HybridGrounder()
    raise ValueError(f"Unknown grounder backend: {backend}")
