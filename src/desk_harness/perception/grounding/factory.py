from __future__ import annotations

from typing import Any

from desk_harness.perception.grounding.base import Grounder
from desk_harness.perception.grounding.hybrid import HybridGrounder


def build_grounder(cfg: dict[str, Any] | None = None) -> Grounder:
    cfg = cfg or {}
    backend = str(cfg.get("backend") or "hybrid").lower()
    if backend in {"hybrid", "open_vocab", "default", "privileged"}:
        return HybridGrounder()
    raise ValueError(f"Unknown grounder backend: {backend}")
