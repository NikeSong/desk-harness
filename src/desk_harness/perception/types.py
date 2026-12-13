from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class GroundingHit:
    """Open-vocabulary grounding result (image-space). No simulator GT."""

    query_text: str
    camera: str
    # xywh pixel box; optional
    box_xywh: list[float] | None = None
    # centroid pixel
    pixel_uv: list[float] | None = None
    score: float = 0.0
    source: str = "grounder"
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_text": self.query_text,
            "camera": self.camera,
            "box_xywh": self.box_xywh,
            "pixel_uv": self.pixel_uv,
            "score": self.score,
            "source": self.source,
            "meta": self.meta,
        }


@dataclass
class Measurement:
    """Metric estimate in robot/base frame from camera geometry."""

    ref_id: str
    query_text: str
    camera: str
    xyz_base: list[float]
    confidence: float
    source: str
    pixel_uv: list[float] | None = None
    timestamp: float | None = None
    grounding: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ref_id": self.ref_id,
            "query_text": self.query_text,
            "camera": self.camera,
            "xyz_base": self.xyz_base,
            "confidence": self.confidence,
            "source": self.source,
            "pixel_uv": self.pixel_uv,
            "timestamp": self.timestamp,
            "grounding": self.grounding,
        }
