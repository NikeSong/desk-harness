"""Use a FRONT pixel hint to choose among detector boxes, or to point when detection misses."""

from __future__ import annotations

from desk_harness.perception.types import GroundingHit

def _near_px(image_wh: tuple[int, int] | list[int] | None) -> float:
    """A hint selects a box only when it lands on or near that box."""
    if not image_wh or len(image_wh) < 2:
        return 48.0
    longest = max(int(image_wh[0]), int(image_wh[1]), 1)
    return max(24.0, 0.08 * float(longest))


def _hint_uv(
    pixel_hint: list[float] | None,
    box_hint_xywh: list[float] | None,
) -> tuple[float, float] | None:
    if pixel_hint is not None and len(pixel_hint) >= 2:
        return float(pixel_hint[0]), float(pixel_hint[1])
    if box_hint_xywh is not None and len(box_hint_xywh) >= 4:
        x, y, w, h = [float(v) for v in box_hint_xywh[:4]]
        return x + w / 2.0, y + h / 2.0
    return None


def _contains(box: list[float] | None, u: float, v: float, margin: float = 6.0) -> bool:
    if box is None or len(box) < 4:
        return False
    x, y, w, h = [float(v) for v in box[:4]]
    return (x - margin) <= u <= (x + w + margin) and (y - margin) <= v <= (y + h + margin)


def _center_dist(hit: GroundingHit, u: float, v: float) -> float:
    if hit.pixel_uv is None or len(hit.pixel_uv) < 2:
        return 1e9
    du = float(hit.pixel_uv[0]) - u
    dv = float(hit.pixel_uv[1]) - v
    return (du * du + dv * dv) ** 0.5


def apply_pixel_hint(
    hits: list[GroundingHit],
    *,
    query: str,
    camera: str,
    pixel_hint: list[float] | None = None,
    box_hint_xywh: list[float] | None = None,
    image_wh: tuple[int, int] | list[int] | None = None,
) -> list[GroundingHit]:
    """Put the hinted instance first. If no box is near the hint, measure the hint itself."""
    hint = _hint_uv(pixel_hint, box_hint_xywh)
    if hint is None:
        return hits
    u, v = hint
    chosen: GroundingHit | None = None
    containing = [hit for hit in hits if _contains(hit.box_xywh, u, v)]
    if containing:
        chosen = max(containing, key=lambda hit: float(hit.score))
    elif hits:
        nearest = min(hits, key=lambda hit: _center_dist(hit, u, v))
        if _center_dist(nearest, u, v) <= _near_px(image_wh):
            chosen = nearest
    if chosen is None:
        pointed = GroundingHit(
            query_text=query,
            camera=camera,
            pixel_uv=[u, v],
            box_xywh=None if box_hint_xywh is None else [float(x) for x in box_hint_xywh[:4]],
            score=1.0,
            source="pixel_hint",
            meta={"pixel_hint": [u, v]},
        )
        return [pointed, *hits]
    rest = [hit for hit in hits if hit is not chosen]
    return [chosen, *rest]


def choose_detection(
    detections: list[dict],
    pixel_hint: list[float] | None = None,
    box_hint_xywh: list[float] | None = None,
    image_wh: tuple[int, int] | list[int] | None = None,
) -> dict | None:
    """Same selection for capability-level detection lists."""
    hits = [
        GroundingHit(
            query_text="",
            camera="front",
            pixel_uv=list(det.get("center_uv") or []),
            box_xywh=list(det.get("box_xywh") or []) or None,
            score=float(det.get("confidence") or 0.0),
            source="yolo_world",
        )
        for det in detections
    ]
    ordered = apply_pixel_hint(
        hits,
        query="",
        camera="front",
        pixel_hint=pixel_hint,
        box_hint_xywh=box_hint_xywh,
        image_wh=image_wh,
    )
    if not ordered or ordered[0].source == "pixel_hint":
        return None
    chosen = ordered[0]
    for det in detections:
        if list(det.get("center_uv") or []) == list(chosen.pixel_uv or []):
            return det
    return detections[0] if detections else None
