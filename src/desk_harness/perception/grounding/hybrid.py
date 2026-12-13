from __future__ import annotations

import numpy as np

from desk_harness.perception.grounding.base import Grounder
from desk_harness.perception.types import GroundingHit


class HybridGrounder(Grounder):
    """Pointing grounder: the pixel or box the model gives is the measurement.

    No color table, no object catalog, no task-specific snap.
    """

    name = "hybrid"

    def ground(
        self,
        image: np.ndarray,
        query: str,
        *,
        camera: str = "front",
        pixel_hint: list[float] | None = None,
        box_hint_xywh: list[float] | None = None,
    ) -> list[GroundingHit]:
        img = np.asarray(image)
        h, w = img.shape[:2]
        q = (query or "").strip()

        if pixel_hint is not None and len(pixel_hint) >= 2:
            u, v = float(pixel_hint[0]), float(pixel_hint[1])
            if 0 <= u < w and 0 <= v < h:
                return [
                    GroundingHit(
                        query_text=q,
                        camera=camera,
                        pixel_uv=[u, v],
                        box_xywh=_box_around(u, v, w, h, 24),
                        score=0.9,
                        source="vlm_pixel_hint",
                        meta={"guided_by_model": True},
                    )
                ]
            return []

        if box_hint_xywh is not None and len(box_hint_xywh) >= 4:
            x, y, bw, bh = [float(x) for x in box_hint_xywh[:4]]
            u, v = x + bw / 2, y + bh / 2
            if 0 <= u < w and 0 <= v < h:
                return [
                    GroundingHit(
                        query_text=q,
                        camera=camera,
                        pixel_uv=[u, v],
                        box_xywh=[x, y, bw, bh],
                        score=0.88,
                        source="vlm_box_hint",
                        meta={"guided_by_model": True},
                    )
                ]
        return []


def _box_around(u: float, v: float, w: int, h: int, half: float) -> list[float]:
    x = max(0.0, u - half)
    y = max(0.0, v - half)
    return [x, y, min(float(w) - x, 2 * half), min(float(h) - y, 2 * half)]
