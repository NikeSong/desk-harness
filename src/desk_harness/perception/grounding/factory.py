from __future__ import annotations

from typing import Any

from desk_harness.perception.grounding.base import Grounder
from desk_harness.perception.grounding.hybrid import HybridGrounder
from desk_harness.perception.grounding.yolo_world import YoloWorldGrounder


def build_grounder(cfg: dict[str, Any] | None = None) -> Grounder:
    cfg = cfg or {}
    backend = str(cfg.get("backend") or "yolo_world").lower()
    if backend in {"yolo_world", "open_vocab", "default"}:
        return YoloWorldGrounder(cfg)
    if backend in {"hybrid", "privileged"}:
        # privileged locate bypasses the grounder; hybrid is an explicit debug pointing path.
        return HybridGrounder()
    raise ValueError(f"Unknown grounder backend: {backend}")
