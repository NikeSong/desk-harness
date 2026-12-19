"""Keep a detected box aligned while the arm moves.

YOLO-World re-anchors the box when a detection finishes. Between detections a
local patch search follows the same box. The language model is not in this loop.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import numpy as np

from desk_harness.perception.detect import Detector


def _gray(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        return arr.astype(np.float32)
    rgb = arr[..., :3].astype(np.float32)
    return rgb.mean(axis=2)


def nearest_detection(
    detections: list[dict],
    center_uv: list[float],
    image_wh: tuple[int, int],
) -> dict | None:
    """Keep the detection that still belongs to the tracked instance.

    The highest-scoring box for the same words can be a different object.
    A jump beyond the local neighborhood is ignored so the previous box stays.
    """
    if not detections or len(center_uv) < 2:
        return None
    span = max(int(image_wh[0]), int(image_wh[1]), 1)
    limit = max(36.0, 0.12 * float(span))
    best = None
    best_dist = None
    cx, cy = float(center_uv[0]), float(center_uv[1])
    for det in detections:
        uv = det.get("center_uv")
        if not isinstance(uv, (list, tuple)) or len(uv) < 2:
            continue
        dist = float(((float(uv[0]) - cx) ** 2 + (float(uv[1]) - cy) ** 2) ** 0.5)
        if best_dist is None or dist < best_dist:
            best = det
            best_dist = dist
    if best is None or best_dist is None or best_dist > limit:
        return None
    return best


def follow_box(
    previous: np.ndarray,
    current: np.ndarray,
    box_xywh: list[float],
    *,
    search_px: int = 18,
) -> list[float] | None:
    """Shift a box by matching its previous patch in a local window."""
    prev = _gray(previous)
    cur = _gray(current)
    if prev.shape != cur.shape:
        return None
    h, w = prev.shape
    x, y, bw, bh = [float(v) for v in box_xywh]
    x0 = int(round(x))
    y0 = int(round(y))
    x1 = int(round(x + bw))
    y1 = int(round(y + bh))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    x0 = max(0, min(w - 1, x0))
    y0 = max(0, min(h - 1, y0))
    x1 = max(x0 + 1, min(w, x1))
    y1 = max(y0 + 1, min(h, y1))
    patch = prev[y0:y1, x0:x1]
    if patch.size < 16 or float(np.std(patch)) < 4.0:
        return None
    best = None
    best_score = None
    for dy in range(-search_px, search_px + 1, 2):
        for dx in range(-search_px, search_px + 1, 2):
            nx0, ny0 = x0 + dx, y0 + dy
            nx1, ny1 = x1 + dx, y1 + dy
            if nx0 < 0 or ny0 < 0 or nx1 > w or ny1 > h:
                continue
            window = cur[ny0:ny1, nx0:nx1]
            if window.shape != patch.shape:
                continue
            score = float(np.mean((window - patch) ** 2))
            if best_score is None or score < best_score:
                best_score = score
                best = [float(nx0), float(ny0), float(nx1 - nx0), float(ny1 - ny0)]
    if best is None or best_score is None:
        return None
    # A flat or unrelated patch should not drag the box.
    if best_score > 900.0:
        return None
    return best


class LiveBoxTrack:
    """Latest box for one visual query. Detection runs off the control thread."""

    def __init__(
        self,
        detector: Detector,
        query: str,
        *,
        box_xywh: list[float],
        center_uv: list[float],
        image: np.ndarray,
        detect_every_s: float = 0.45,
    ):
        self.detector = detector
        self.query = query.strip()
        self.detect_every_s = float(detect_every_s)
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._future: Future | None = None
        self._last_detect_at = 0.0
        self._image = np.asarray(image).copy()
        self.box_xywh = [float(v) for v in box_xywh]
        self.center_uv = [float(v) for v in center_uv]
        self.source = "seed"
        self.ok = True
        self.misses = 0

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ok": self.ok,
                "query": self.query,
                "box_xywh": list(self.box_xywh),
                "center_uv": list(self.center_uv),
                "source": self.source,
                "misses": self.misses,
            }

    def observe(self, image: np.ndarray) -> dict[str, Any]:
        frame = np.asarray(image)
        shifted = follow_box(self._image, frame, self.box_xywh)
        with self._lock:
            if shifted is not None:
                self.box_xywh = shifted
                self.center_uv = [
                    shifted[0] + shifted[2] / 2.0,
                    shifted[1] + shifted[3] / 2.0,
                ]
                self.source = "follow"
                self.ok = True
                self.misses = 0
            elif self.source != "detect":
                self.misses += 1
                if self.misses >= 8:
                    self.ok = False
        # A finished YOLO result replaces the local follow.
        self._collect_detection()
        self._image = frame.copy()
        now = time.monotonic()
        if self._future is None and now - self._last_detect_at >= self.detect_every_s:
            self._last_detect_at = now
            payload = frame.copy()
            self._future = self._pool.submit(self.detector.detect, payload, [self.query])
        return self.snapshot()

    def _collect_detection(self) -> None:
        fut = self._future
        if fut is None or not fut.done():
            return
        self._future = None
        try:
            result = fut.result()
        except Exception:
            return
        if not result.get("ok"):
            return
        dets = result.get("detections") or []
        if not dets:
            with self._lock:
                self.misses += 1
                if self.misses >= 3:
                    self.ok = False
            return
        image = self._image
        wh = (int(image.shape[1]), int(image.shape[0]))
        best = nearest_detection(dets, self.center_uv, wh)
        if best is None:
            with self._lock:
                self.misses += 1
                if self.misses >= 3:
                    self.ok = False
            return
        box = [float(v) for v in best["box_xywh"]]
        with self._lock:
            self.box_xywh = box
            self.center_uv = [float(v) for v in best["center_uv"]]
            self.source = "detect"
            self.ok = True
            self.misses = 0
