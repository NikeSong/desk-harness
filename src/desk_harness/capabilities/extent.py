"""Object extent from 3D points. No object class names."""

from __future__ import annotations

from typing import Any

import numpy as np

from desk_harness.capabilities.geometry import triangulate_pixels, unproject_to_plane


def extent_from_points(points_xyz: list[list[float]] | np.ndarray) -> dict[str, Any]:
    """Axis-aligned and principal extents of a point set, in meters."""
    pts = np.asarray(points_xyz, dtype=float).reshape(-1, 3)
    if pts.shape[0] < 2 or not np.isfinite(pts).all():
        return {"ok": False, "reason": "need_at_least_two_points"}
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    size = hi - lo
    center = 0.5 * (lo + hi)
    out: dict[str, Any] = {
        "ok": True,
        "n_points": int(pts.shape[0]),
        "center_xyz": [float(x) for x in center],
        "aabb_min": [float(x) for x in lo],
        "aabb_max": [float(x) for x in hi],
        "size_xyz_m": [float(x) for x in size],
        "length_m": float(size[0]),
        "width_m": float(size[1]),
        "height_m": float(size[2]),
    }
    if pts.shape[0] >= 3:
        centered = pts - pts.mean(axis=0)
        _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
        axes = vt
        proj = centered @ axes.T
        principal = proj.max(axis=0) - proj.min(axis=0)
        order = np.argsort(-principal)
        out["principal_axes"] = [[float(x) for x in axes[i]] for i in order]
        out["principal_size_m"] = [float(principal[i]) for i in order]
    return out


def extent_from_stereo_pairs(
    pixel_pairs: list[tuple[list[float], list[float]]],
    calib_a: dict[str, Any],
    calib_b: dict[str, Any],
    image_wh_a: tuple[int, int],
    image_wh_b: tuple[int, int],
) -> dict[str, Any]:
    """Corresponding pixel pairs on two cameras → 3D points → extent."""
    points: list[list[float]] = []
    rejected = 0
    for pix_a, pix_b in pixel_pairs:
        hit = triangulate_pixels(pix_a, pix_b, calib_a, calib_b, image_wh_a, image_wh_b)
        if hit.get("ok") and hit.get("xyz") is not None:
            points.append([float(x) for x in hit["xyz"]])
        else:
            rejected += 1
    if len(points) < 2:
        return {"ok": False, "reason": "too_few_stereo_points", "rejected": rejected, "n_points": len(points)}
    out = extent_from_points(points)
    out["rejected"] = rejected
    out["points_xyz"] = points
    out["source"] = "stereo_pairs"
    return out


def pixels_from_box(box_xywh: list[float], *, samples_per_edge: int = 4) -> list[list[float]]:
    """Sample the detection box border. Axis-aligned; not a tight mask."""
    x, y, w, h = [float(v) for v in box_xywh[:4]]
    n = max(1, int(samples_per_edge))
    pts: list[list[float]] = []
    for i in range(n + 1):
        t = i / n
        pts.append([x + t * w, y])
        pts.append([x + t * w, y + h])
        pts.append([x, y + t * h])
        pts.append([x + w, y + t * h])
    return pts


def footprint_from_pixels(
    pixels_uv: list[list[float]],
    calib: dict[str, Any],
    image_wh: tuple[int, int],
    *,
    plane_z: float = 0.0,
) -> dict[str, Any]:
    """Silhouette pixels dropped onto a plane. Gives planar span; height stays unknown."""
    w, h = int(image_wh[0]), int(image_wh[1])
    points: list[list[float]] = []
    for uv in pixels_uv:
        hit = unproject_to_plane(
            float(uv[0]),
            float(uv[1]),
            w,
            h,
            calib["pos"],
            calib["mat"],
            float(calib["fovy_deg"]),
            plane_z=plane_z,
        )
        if hit is not None:
            points.append([float(x) for x in hit])
    if len(points) < 2:
        return {"ok": False, "reason": "too_few_plane_points", "n_points": len(points)}
    out = extent_from_points(points)
    out["height_m"] = None
    out["height_known"] = False
    out["assumption"] = "table_plane"
    out["source"] = "plane_footprint"
    out["points_xyz"] = points
    return out
