from __future__ import annotations

import time
import uuid
from typing import Any

import numpy as np

from desk_harness.capabilities.extent import footprint_from_pixels, pixels_from_box
from desk_harness.capabilities.geometry import TABLE_Z, unproject_to_plane
from desk_harness.perception.grounding.base import Grounder
from desk_harness.perception.hint import apply_pixel_hint
from desk_harness.perception.types import GroundingHit, Measurement

# Generic grasp height above the table plane. Not an object class.
_GRASP_Z_M = 0.012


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
        z_offset = _GRASP_Z_M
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
    img = np.asarray(image)
    h, w = int(img.shape[0]), int(img.shape[1])
    # Fail loud on OOB hints — silent drop previously became not_grounded and burned turns.
    if pixel_hint is not None and len(pixel_hint) >= 2:
        u, v = float(pixel_hint[0]), float(pixel_hint[1])
        if not (0.0 <= u < float(w) and 0.0 <= v < float(h)):
            return {
                "ok": False,
                "reason": "pixel_hint_out_of_bounds",
                "query": query,
                "camera": camera,
                "pixel_hint": [u, v],
                "image_wh": [w, h],
                "hint": (
                    f"pixel_hint [{u:.0f},{v:.0f}] is outside this {camera} frame ({w}x{h}). "
                    f"Use u in [0,{w - 1}], v in [0,{h - 1}] (origin top-left). "
                    "Do NOT scale as if the image were 1280-wide."
                ),
            }
    if box_hint_xywh is not None and len(box_hint_xywh) >= 4:
        x, y, bw, bh = [float(x) for x in box_hint_xywh[:4]]
        cu, cv = x + bw / 2.0, y + bh / 2.0
        if not (0.0 <= cu < float(w) and 0.0 <= cv < float(h)):
            return {
                "ok": False,
                "reason": "pixel_hint_out_of_bounds",
                "query": query,
                "camera": camera,
                "box_hint_xywh": [x, y, bw, bh],
                "image_wh": [w, h],
                "hint": (
                    f"box_hint center outside {camera} frame ({w}x{h}). "
                    f"Keep the box inside u∈[0,{w - 1}], v∈[0,{h - 1}]."
                ),
            }
    hits = grounder.ground(
        img,
        query,
        camera=camera,
        pixel_hint=pixel_hint,
        box_hint_xywh=box_hint_xywh,
    )
    hits = apply_pixel_hint(
        hits,
        query=query,
        camera=camera,
        pixel_hint=pixel_hint,
        box_hint_xywh=box_hint_xywh,
        image_wh=(w, h),
    )
    if not hits:
        err = getattr(grounder, "last_error", None)
        if isinstance(err, dict) and err.get("reason"):
            return {
                "ok": False,
                "reason": err.get("reason"),
                "query": query,
                "camera": camera,
                "image_wh": [w, h],
                "hint": err.get("hint")
                or "Detector failed. Check ROBOFLOW_API_KEY, then locate again with a short visual query.",
                "detector": {k: v for k, v in err.items() if k != "hint"},
            }
        return {
            "ok": False,
            "reason": "not_grounded",
            "query": query,
            "image_wh": [w, h],
            "hint": (
                f"YOLO-World found no box for this query on {camera} ({w}x{h}). "
                "Rephrase with a short visual description of what you see, or look() and locate again."
            ),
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
    out["center_uv"] = m.pixel_uv
    out["box_xywh"] = best.box_xywh
    out["candidates"] = [h.to_dict() for h in hits[:5]]
    if best.box_xywh is not None:
        size = footprint_from_pixels(
            pixels_from_box(best.box_xywh),
            {"pos": cam_pos, "mat": cam_mat, "fovy_deg": fovy_deg},
            (w, h),
            plane_z=table_z,
        )
        if size.get("ok"):
            out["size"] = {
                "length_m": size.get("length_m"),
                "width_m": size.get("width_m"),
                "height_m": None,
                "height_known": False,
                "size_xyz_m": size.get("size_xyz_m"),
                "assumption": "table_plane_box_footprint",
            }
    if len(hits) > 1 and float(hits[1].score) >= float(best.score) - 0.05:
        out["ambiguous"] = True
        out["note"] = (
            "Several similar detections. Pass pixel_hint=[u,v] on the object you mean, "
            "in the FRONT image you were shown."
        )
    return out
