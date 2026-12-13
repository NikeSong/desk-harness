"""Table-plane geometry. No object colors and no task catalog."""

from __future__ import annotations

import numpy as np

TABLE_Z = 0.0


def unproject_to_plane(
    u: float,
    v: float,
    width: int,
    height: int,
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    fovy_deg: float,
    *,
    plane_z: float = 0.0,
) -> np.ndarray | None:
    cam_pos = np.asarray(cam_pos, dtype=float).reshape(3)
    r = np.asarray(cam_mat, dtype=float).reshape(3, 3)
    fovy = np.deg2rad(fovy_deg)
    aspect = width / max(1.0, float(height))
    x = (2.0 * (u + 0.5) / width - 1.0) * np.tan(fovy / 2.0) * aspect
    y = (1.0 - 2.0 * (v + 0.5) / height) * np.tan(fovy / 2.0)
    ray_cam = np.array([x, y, -1.0], dtype=float)
    ray_cam /= np.linalg.norm(ray_cam)
    ray_world = r @ ray_cam
    if abs(ray_world[2]) < 1e-8:
        return None
    t = (plane_z - cam_pos[2]) / ray_world[2]
    if t <= 0:
        return None
    return cam_pos + t * ray_world
