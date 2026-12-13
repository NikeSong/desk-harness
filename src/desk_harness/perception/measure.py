from __future__ import annotations

import time
import uuid
from typing import Any

import numpy as np

from desk_harness.perception.color_plane import NOMINAL_CUBE_SIZE, TABLE_Z, unproject_to_plane
from desk_harness.perception.grounding.base import Grounder
from desk_harness.perception.types import GroundingHit, Measurement


def measure_from_grounding(
    hit: GroundingHit,
    *,
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    fovy_deg: float,
    image_shape: tuple[int, int],
    table_z: float = TABLE_Z,
    z_offset: float | None = None,
) -> Measurement | None:
    """Pixel/box hit → xyz on table plane using known camera calibration."""
    h, w = image_shape[:2]
    if hit.pixel_uv is None and hit.box_xywh is not None:
        x, y, bw, bh = hit.box_xywh
        u, v = x + bw / 2, y + bh / 2
    elif hit.pixel_uv is not None:
        u, v = float(hit.pixel_uv[0]), float(hit.pixel_uv[1])
    else:
        return None

    hit_xyz = unproject_to_plane(u, v, w, h, cam_pos, cam_mat, fovy_deg, plane_z=table_z)
    if hit_xyz is None:
        return None
    if z_offset is None:
        q = hit.query_text.lower()
        z_offset = (
            0.02
            if (
                "plate" in q
                or "盘" in q
                or "碗" in q
                or "盒" in q
                or "盖" in q
                or "container" in q
                or "box" in q
                or "lid" in q
                or "dish" in q
                or "bowl" in q
                or "淡蓝" in q
                or "浅蓝" in q
            )
            else NOMINAL_CUBE_SIZE / 2
        )
    xyz = [float(hit_xyz[0]), float(hit_xyz[1]), float(table_z + z_offset)]
    return Measurement(
        ref_id=str(uuid.uuid4())[:8],
        query_text=hit.query_text,
        camera=hit.camera,
        xyz_base=xyz,
        confidence=float(hit.score),
        source=f"measure+{hit.source}",
        pixel_uv=[u, v],
        timestamp=time.time(),
        grounding=hit.to_dict(),
    )


def locate_object(
    grounder: Grounder,
    image: np.ndarray,
    query: str,
    *,
    camera: str,
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    fovy_deg: float,
    pixel_hint: list[float] | None = None,
    box_hint_xywh: list[float] | None = None,
    table_z: float = TABLE_Z,
    min_confidence: float = 0.2,
) -> dict[str, Any]:
    """End-to-end locate for skills: ground → measure → JSON for tools/model."""
    hits = grounder.ground(
        image,
        query,
        camera=camera,
        pixel_hint=pixel_hint,
        box_hint_xywh=box_hint_xywh,
    )
    if not hits:
        return {
            "ok": False,
            "reason": "not_grounded",
            "query": query,
            "hint": "Vision model should pass pixel_hint/box_hint after viewing the camera image, or rephrase query / look().",
        }
    best = hits[0]
    if best.score < min_confidence and not (pixel_hint or box_hint_xywh):
        return {
            "ok": False,
            "reason": "low_confidence",
            "query": query,
            "score": best.score,
            "candidates": [h.to_dict() for h in hits[:3]],
        }
    m = measure_from_grounding(
        best,
        cam_pos=cam_pos,
        cam_mat=cam_mat,
        fovy_deg=fovy_deg,
        image_shape=image.shape,
        table_z=table_z,
    )
    if m is None:
        return {"ok": False, "reason": "unproject_failed", "query": query, "grounding": best.to_dict()}
    out = m.to_dict()
    out["ok"] = True
    out["xyz"] = m.xyz_base  # alias for skills
    out["candidates"] = [h.to_dict() for h in hits[:3]]
    return out
