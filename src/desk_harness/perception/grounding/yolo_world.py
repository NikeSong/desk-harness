from __future__ import annotations

import threading
from typing import Any

import numpy as np

from desk_harness.perception.detect import Detector, build_detector
from desk_harness.perception.grounding.base import Grounder
from desk_harness.perception.types import GroundingHit


class YoloWorldGrounder(Grounder):
    """Open-vocabulary boxes and centers from YOLO-World. Model pixels are ignored."""

    name = "yolo_world"

    def __init__(self, cfg: dict[str, Any] | None = None, *, detector: Detector | None = None):
        self.cfg = dict(cfg or {})
        self.detector = detector or self.cfg.get("detector") or build_detector(self.cfg.get("yolo_world") or self.cfg)
        self._tls = threading.local()
        self.min_confidence = float(self.cfg.get("min_confidence") or 0.05)

    @property
    def last_error(self) -> dict[str, Any] | None:
        return getattr(self._tls, "last_error", None)

    @last_error.setter
    def last_error(self, value: dict[str, Any] | None) -> None:
        self._tls.last_error = value

    def ground(
        self,
        image: np.ndarray,
        query: str,
        *,
        camera: str = "front",
        pixel_hint: list[float] | None = None,
        box_hint_xywh: list[float] | None = None,
    ) -> list[GroundingHit]:
        del pixel_hint, box_hint_xywh
        self.last_error = None
        q = (query or "").strip()
        result = self.detector.detect(np.asarray(image), [q] if q else [])
        if not result.get("ok"):
            self.last_error = dict(result)
            return []
        hits: list[GroundingHit] = []
        for det in result.get("detections") or []:
            score = float(det.get("confidence") or 0.0)
            if score < self.min_confidence:
                continue
            hits.append(
                GroundingHit(
                    query_text=q,
                    camera=camera,
                    pixel_uv=[float(x) for x in det["center_uv"]],
                    box_xywh=[float(x) for x in det["box_xywh"]],
                    score=score,
                    source="yolo_world",
                    meta={
                        "class_name": det.get("class_name"),
                        "model": result.get("model"),
                        "image_wh": result.get("image_wh"),
                    },
                )
            )
        return hits
