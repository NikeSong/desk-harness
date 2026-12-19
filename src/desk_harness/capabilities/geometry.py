"""Camera rays and 3D points. No object names and no task rules."""

from __future__ import annotations

from typing import Any

import numpy as np

TABLE_Z = 0.0


def pixel_ray(
    u: float,
    v: float,
    width: int,
    height: int,
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    fovy_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Pinhole ray in the robot base frame.

    ``cam_mat`` columns are the camera axes in the base frame (MuJoCo convention).
    The camera looks along camera -Z. Pixel centers use the +0.5 convention.
    """
    origin = np.asarray(cam_pos, dtype=float).reshape(3)
    rotation = np.asarray(cam_mat, dtype=float).reshape(3, 3)
    fovy = np.deg2rad(float(fovy_deg))
    aspect = float(width) / max(1.0, float(height))
    x = (2.0 * (float(u) + 0.5) / float(width) - 1.0) * np.tan(fovy / 2.0) * aspect
    y = (1.0 - 2.0 * (float(v) + 0.5) / float(height)) * np.tan(fovy / 2.0)
    ray_cam = np.array([x, y, -1.0], dtype=float)
    ray_cam /= np.linalg.norm(ray_cam)
    direction = rotation @ ray_cam
    direction /= np.linalg.norm(direction)
    return origin, direction


def intersect_ray_plane(
    origin: np.ndarray,
    direction: np.ndarray,
    *,
    plane_z: float = TABLE_Z,
) -> np.ndarray | None:
    origin = np.asarray(origin, dtype=float).reshape(3)
    direction = np.asarray(direction, dtype=float).reshape(3)
    if abs(float(direction[2])) < 1e-8:
        return None
    t = (float(plane_z) - float(origin[2])) / float(direction[2])
    if t <= 0:
        return None
    return origin + t * direction


def unproject_to_plane(
    u: float,
    v: float,
    width: int,
    height: int,
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    fovy_deg: float,
    *,
    plane_z: float = TABLE_Z,
) -> np.ndarray | None:
    origin, direction = pixel_ray(u, v, width, height, cam_pos, cam_mat, fovy_deg)
    return intersect_ray_plane(origin, direction, plane_z=plane_z)


def triangulate_rays(
    origin_a: np.ndarray,
    direction_a: np.ndarray,
    origin_b: np.ndarray,
    direction_b: np.ndarray,
    *,
    min_angle_deg: float = 8.0,
    max_gap_m: float = 0.03,
) -> dict[str, Any]:
    """Closest point of two base-frame rays. Height is the returned z, not a table assumption."""
    o1 = np.asarray(origin_a, dtype=float).reshape(3)
    d1 = np.asarray(direction_a, dtype=float).reshape(3)
    o2 = np.asarray(origin_b, dtype=float).reshape(3)
    d2 = np.asarray(direction_b, dtype=float).reshape(3)
    n1 = float(np.linalg.norm(d1))
    n2 = float(np.linalg.norm(d2))
    if n1 < 1e-9 or n2 < 1e-9:
        return {"ok": False, "reason": "bad_ray"}
    d1 = d1 / n1
    d2 = d2 / n2
    cosang = float(np.clip(np.dot(d1, d2), -1.0, 1.0))
    angle_deg = float(np.degrees(np.arccos(cosang)))
    # 0° and 180° are both parallel; a large crossing angle is the stable case.
    separation_deg = min(angle_deg, 180.0 - angle_deg)
    w0 = o1 - o2
    a = float(np.dot(d1, d1))
    b = float(np.dot(d1, d2))
    c = float(np.dot(d2, d2))
    d = float(np.dot(d1, w0))
    e = float(np.dot(d2, w0))
    denom = a * c - b * b
    if abs(denom) < 1e-10 or separation_deg < float(min_angle_deg):
        return {
            "ok": False,
            "reason": "rays_nearly_parallel",
            "angle_deg": angle_deg,
            "separation_deg": separation_deg,
        }
    t = (b * e - c * d) / denom
    s = (a * e - b * d) / denom
    if t <= 0 or s <= 0:
        return {
            "ok": False,
            "reason": "intersection_behind_camera",
            "angle_deg": angle_deg,
            "t": float(t),
            "s": float(s),
        }
    p1 = o1 + t * d1
    p2 = o2 + s * d2
    gap = float(np.linalg.norm(p1 - p2))
    xyz = 0.5 * (p1 + p2)
    ok = gap <= float(max_gap_m)
    return {
        "ok": ok,
        "reason": None if ok else "ray_gap_too_large",
        "xyz": [float(x) for x in xyz],
        "gap_m": gap,
        "angle_deg": angle_deg,
        "range_a_m": float(t),
        "range_b_m": float(s),
    }


def triangulate_pixels(
    pixel_a: list[float] | tuple[float, float],
    pixel_b: list[float] | tuple[float, float],
    calib_a: dict[str, Any],
    calib_b: dict[str, Any],
    image_wh_a: tuple[int, int],
    image_wh_b: tuple[int, int],
    *,
    min_angle_deg: float = 8.0,
    max_gap_m: float = 0.03,
) -> dict[str, Any]:
    """Two camera pixels → one base-frame XYZ, including height."""
    wa, ha = int(image_wh_a[0]), int(image_wh_a[1])
    wb, hb = int(image_wh_b[0]), int(image_wh_b[1])
    origin_a, dir_a = pixel_ray(
        float(pixel_a[0]),
        float(pixel_a[1]),
        wa,
        ha,
        calib_a["pos"],
        calib_a["mat"],
        float(calib_a["fovy_deg"]),
    )
    origin_b, dir_b = pixel_ray(
        float(pixel_b[0]),
        float(pixel_b[1]),
        wb,
        hb,
        calib_b["pos"],
        calib_b["mat"],
        float(calib_b["fovy_deg"]),
    )
    out = triangulate_rays(
        origin_a,
        dir_a,
        origin_b,
        dir_b,
        min_angle_deg=min_angle_deg,
        max_gap_m=max_gap_m,
    )
    out["pixel_a"] = [float(pixel_a[0]), float(pixel_a[1])]
    out["pixel_b"] = [float(pixel_b[0]), float(pixel_b[1])]
    return out
