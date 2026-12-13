from __future__ import annotations

import re
from typing import Any

import numpy as np

from desk_harness.perception.color_plane import (
    _connected_centroids,
    _hsv_mask,
    unproject_to_plane,
)
from desk_harness.perception.grounding.base import Grounder
from desk_harness.perception.types import GroundingHit

# Appearance cues extracted FROM the model's query text — not a task registry.
_COLOR_WORDS = {
    "red": "red",
    "blue": "blue",
    "green": "green",
    "yellow": "yellow",
    "orange": "orange",
    # Cyan flat dish on the desk (users often call it 盒子/盖子).
    "cyan": "plate",
    "plate": "plate",
    "盘子": "plate",
    "盘子里": "plate",
    "盘": "plate",
    "盒子": "plate",
    "盒": "plate",
    "盖子": "plate",
    "盖": "plate",
    "碗": "plate",
    "淡蓝": "plate",
    "浅蓝": "plate",
    "青色": "plate",
    "box": "plate",
    "lid": "plate",
    "dish": "plate",
    "bowl": "plate",
    "container": "plate",
    "红": "red",
    "蓝": "blue",
    "绿": "green",
    "黄": "yellow",
    "橙": "orange",
}


class HybridGrounder(Grounder):
    """General grounder driven by query text + optional VLM pixel/box hints.

    Priority:
      1) Explicit pixel_hint / box_hint from the vision model (disambiguation)
      2) Appearance words in the query (color) → HSV region
      3) Fail with low-confidence empty list (skills should look / ask model again)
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

        color_key = _color_from_query(q)

        if pixel_hint is not None and len(pixel_hint) >= 2:
            u, v = float(pixel_hint[0]), float(pixel_hint[1])
            if not (0 <= u < w and 0 <= v < h):
                # Out-of-bounds hint — ignore and fall through (HSV / empty).
                pass
            else:
                color_ok = (not color_key) or _pixel_matches_color(img, u, v, color_key)
                if color_ok:
                    return [
                        GroundingHit(
                            query_text=q,
                            camera=camera,
                            pixel_uv=[u, v],
                            box_xywh=_box_around(u, v, w, h, 24),
                            score=0.9,
                            source="vlm_pixel_hint",
                            meta={
                                "guided_by_model": True,
                                "color_key": color_key,
                                "color_matched": True,
                            },
                        )
                    ]
                # Hint landed off the named color (common VLM miss). Snap to nearest
                # same-color blob near the hint; else fall through to HSV. Never trust
                # a color-mismatched pixel as the grasp point — that causes empty grabs.
                if color_key:
                    snapped = _snap_hint_to_color_blob(img, u, v, color_key, q, camera)
                    if snapped is not None:
                        return [snapped]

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

        if color_key:
            hits = _ground_by_color(img, color_key, q, camera)
            if hits:
                return hits

        # No reliable open-vocab local model bundled: return empty so the LLM can
        # look() / pass pixel_hint after seeing the image.
        return []


class LegacyColorGrounder(Grounder):
    name = "legacy_color"

    def ground(
        self,
        image: np.ndarray,
        query: str,
        *,
        camera: str = "front",
        pixel_hint: list[float] | None = None,
        box_hint_xywh: list[float] | None = None,
    ) -> list[GroundingHit]:
        if pixel_hint or box_hint_xywh:
            return HybridGrounder().ground(
                image, query, camera=camera, pixel_hint=pixel_hint, box_hint_xywh=box_hint_xywh
            )
        color_key = _color_from_query(query) or query.strip().lower()
        return _ground_by_color(np.asarray(image), color_key, query, camera)


def _color_from_query(query: str) -> str | None:
    q = query.lower()
    # Prefer longer / explicit tokens
    for word, key in sorted(_COLOR_WORDS.items(), key=lambda kv: -len(kv[0])):
        if word in q:
            return key
    return None


def _ground_by_color(img: np.ndarray, color_key: str, query: str, camera: str) -> list[GroundingHit]:
    try:
        mask = _hsv_mask(img, color_key if color_key != "plate" else "plate")
    except Exception:  # noqa: BLE001
        return []
    h, w = mask.shape
    blobs = _connected_centroids(mask)
    # Default front-cam calibration for workspace gating (skills re-measure with live calib).
    cam_pos = np.array([0.45, 0.0, 0.35])
    cam_mat = np.array([[0.0, -0.8660254, 0.5], [1.0, 0.0, 0.0], [0.0, 0.5, 0.8660254]])
    ws = ((0.08, 0.32), (-0.16, 0.20))
    hits: list[GroundingHit] = []
    for cy, cx, area in sorted(blobs, key=lambda b: -b[2]):
        if area < (120 if color_key == "plate" else 20):
            continue
        # Cubes are small; large "blue" blobs are usually the cyan plate — reject them.
        if area > (25000 if color_key == "plate" else 2200):
            continue
        hit = unproject_to_plane(cx, cy, w, h, cam_pos, cam_mat, 45.0, plane_z=0.0)
        if hit is None:
            continue
        x, y = float(hit[0]), float(hit[1])
        if not (ws[0][0] <= x <= ws[0][1] and ws[1][0] <= y <= ws[1][1]):
            continue
        # Desk plate sits near +y≈0.13; cube tasks should prefer the near-robot patch.
        if color_key != "plate" and y > 0.09:
            continue
        side = max(8.0, (area**0.5))
        # Prefer cube-sized areas (~300–1500px) over tiny noise.
        size_score = float(min(1.0, area / (1500.0 if color_key == "plate" else 800.0)))
        hits.append(
            GroundingHit(
                query_text=query,
                camera=camera,
                pixel_uv=[float(cx), float(cy)],
                box_xywh=[float(cx - side / 2), float(cy - side / 2), side, side],
                score=size_score,
                source="legacy_hsv_from_query_text",
                meta={"color_key": color_key, "area": int(area), "xy": [x, y]},
            )
        )
    if not hits:
        return []
    # Prefer mid-size cube blobs (not the largest plate-like region).
    def _rank(g: GroundingHit) -> float:
        area = float((g.meta or {}).get("area", 0))
        ideal = 900.0 if color_key != "plate" else 8000.0
        return -abs(area - ideal)

    hits.sort(key=_rank)
    return hits[:3]


def _box_around(u: float, v: float, w: int, h: int, half: float) -> list[float]:
    x = max(0.0, u - half)
    y = max(0.0, v - half)
    return [x, y, min(float(w) - x, 2 * half), min(float(h) - y, 2 * half)]


def _snap_hint_to_color_blob(
    img: np.ndarray,
    u: float,
    v: float,
    color_key: str,
    query: str,
    camera: str,
    *,
    max_px: float = 120.0,
) -> GroundingHit | None:
    """If VLM pointed near the right object but missed the color, pull to nearest blob."""
    hits = _ground_by_color(img, color_key, query, camera)
    if not hits:
        return None
    best = None
    best_d = None
    for hit in hits:
        pu, pv = hit.pixel_uv or [0.0, 0.0]
        d = float(((pu - u) ** 2 + (pv - v) ** 2) ** 0.5)
        if best_d is None or d < best_d:
            best, best_d = hit, d
    if best is None or best_d is None or best_d > max_px:
        # Too far from hint — still prefer HSV best blob over a wrong pixel, but mark it.
        if hits:
            hit = hits[0]
            return GroundingHit(
                query_text=query,
                camera=camera,
                pixel_uv=hit.pixel_uv,
                box_xywh=hit.box_xywh,
                score=min(0.8, float(hit.score)),
                source="hsv_after_bad_vlm_hint",
                meta={
                    "guided_by_model": False,
                    "rejected_hint_uv": [u, v],
                    "color_key": color_key,
                    "hint_blob_dist_px": best_d,
                },
            )
        return None
    return GroundingHit(
        query_text=query,
        camera=camera,
        pixel_uv=best.pixel_uv,
        box_xywh=best.box_xywh,
        score=0.85,
        source="vlm_hint_snapped_to_hsv",
        meta={
            "guided_by_model": True,
            "hint_uv": [u, v],
            "snapped_uv": best.pixel_uv,
            "snap_dist_px": best_d,
            "color_key": color_key,
        },
    )


def _pixel_matches_color(img: np.ndarray, u: float, v: float, color_key: str, radius: int = 6) -> bool:
    try:
        mask = _hsv_mask(img, color_key if color_key != "plate" else "plate")
    except Exception:  # noqa: BLE001
        return True
    h, w = mask.shape
    ui, vi = int(round(u)), int(round(v))
    y0, y1 = max(0, vi - radius), min(h, vi + radius + 1)
    x0, x1 = max(0, ui - radius), min(w, ui + radius + 1)
    patch = mask[y0:y1, x0:x1]
    return bool(patch.size) and float(patch.mean()) > 0.15
