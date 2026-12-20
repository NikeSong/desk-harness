"""Optional on-device YOLO-World. Falls back to an explicit unavailable result."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from desk_harness.perception.detect import _as_rgb


def local_yolo_available() -> bool:
    try:
        import ultralytics  # noqa: F401
    except Exception:
        return False
    return True


class LocalYoloWorldClient:
    """Run YOLO-World in process when ultralytics and weights are present."""

    def __init__(self, cfg: dict[str, Any] | None = None):
        cfg = dict(cfg or {})
        self.version = str(cfg.get("local_model") or cfg.get("version") or "yolov8s-worldv2.pt")
        self.confidence = float(cfg.get("confidence") if cfg.get("confidence") is not None else 0.05)
        self._model = None
        self._error: str | None = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        if self._error:
            raise RuntimeError(self._error)
        try:
            from ultralytics import YOLOWorld

            model = YOLOWorld(self.version)
        except Exception as exc:
            self._error = f"local_yolo_unavailable:{exc}"
            raise RuntimeError(self._error) from exc
        self._model = model
        return model

    def detect(self, image: np.ndarray, prompts: list[str]) -> dict[str, Any]:
        arr = _as_rgb(np.asarray(image))
        h, w = int(arr.shape[0]), int(arr.shape[1])
        texts = [str(p).strip() for p in prompts if str(p).strip()]
        if not texts:
            return {"ok": False, "reason": "empty_query", "image_wh": [w, h]}
        try:
            with self._lock:
                model = self._load()
                model.set_classes(texts)
                results = model.predict(arr, conf=self.confidence, verbose=False)
        except Exception as exc:
            return {
                "ok": False,
                "reason": "local_yolo_unavailable",
                "error": str(exc),
                "image_wh": [w, h],
            }
        detections: list[dict[str, Any]] = []
        if results:
            boxes = getattr(results[0], "boxes", None)
            names = getattr(results[0], "names", {}) or {}
            if boxes is not None:
                for box in boxes:
                    xyxy = [float(v) for v in box.xyxy[0].tolist()]
                    score = float(box.conf[0]) if box.conf is not None else 0.0
                    cls_id = int(box.cls[0]) if box.cls is not None else -1
                    x0, y0, x1, y1 = xyxy
                    detections.append(
                        {
                            "class_name": str(names.get(cls_id, texts[0])),
                            "confidence": score,
                            "center_uv": [(x0 + x1) / 2.0, (y0 + y1) / 2.0],
                            "box_xywh": [x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0)],
                        }
                    )
        detections.sort(key=lambda d: float(d["confidence"]), reverse=True)
        return {
            "ok": True,
            "detections": detections,
            "image_wh": [w, h],
            "model": self.version,
            "prompts": texts,
            "source": "yolo_world_local",
        }
