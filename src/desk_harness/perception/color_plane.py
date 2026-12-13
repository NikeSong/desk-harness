from __future__ import annotations

from typing import Any

import numpy as np

# HSV ranges for so101-benchmark rendered colors (OpenCV-like H in 0..180).
_HSV_RANGES: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    # High saturation to reject wood texture / shadows.
    "red": [((0, 150, 120), (8, 255, 255)), ((172, 150, 120), (180, 255, 255))],
    "orange": [((9, 160, 150), (20, 255, 255))],
    "yellow": [((22, 140, 140), (38, 255, 255))],
    "green": [((40, 100, 80), (90, 255, 255))],
    "blue": [((95, 120, 100), (130, 255, 255))],
    "plate": [((85, 50, 120), (115, 200, 255))],
}

NOMINAL_CUBE_SIZE = 0.025
TABLE_Z = 0.0
# Desk workspace prior (meters) — rejects robot/background false positives.
_WORKSPACE_XY = ((0.08, 0.32), (-0.16, 0.20))


def locate_in_image(
    image: np.ndarray,
    query: str,
    *,
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    fovy_deg: float,
    table_z: float = TABLE_Z,
    z_offset: float | None = None,
) -> dict[str, Any]:
    """Measure object on the table plane from RGB + known camera calibration.

    Allowed: camera image, camera calib, table plane z, nominal object size prior.
    Forbidden: simulator body / object ground-truth poses.
    """
    q = query.strip().lower()
    if q not in _HSV_RANGES:
        return {"ok": False, "reason": f"unknown_query:{q}"}
    img = np.asarray(image)
    if img.ndim != 3:
        return {"ok": False, "reason": "bad_image"}

    mask = _hsv_mask(img, q)
    h, w = mask.shape
    min_px = 120 if q == "plate" else 20
    max_px = 25000 if q == "plate" else 2500

    blobs = _connected_centroids(mask)
    candidates: list[dict[str, Any]] = []
    for cy, cx, area in blobs:
        if area < min_px or area > max_px:
            continue
        hit = unproject_to_plane(cx, cy, w, h, cam_pos, cam_mat, fovy_deg, plane_z=table_z)
        if hit is None:
            continue
        x, y = float(hit[0]), float(hit[1])
        if not (_WORKSPACE_XY[0][0] <= x <= _WORKSPACE_XY[0][1] and _WORKSPACE_XY[1][0] <= y <= _WORKSPACE_XY[1][1]):
            continue
        candidates.append({"pixel": [cx, cy], "xy": [x, y], "area": int(area), "hit": hit})

    if not candidates:
        return {"ok": False, "reason": "not_found", "query": q, "mask_pixels": int(mask.sum())}

    # Largest in-workspace blob (cubes ~1–3k px; plate much larger).
    best = max(candidates, key=lambda c: c["area"])

    if z_offset is None:
        z_offset = 0.02 if q == "plate" else NOMINAL_CUBE_SIZE / 2
    xyz = [best["xy"][0], best["xy"][1], float(table_z + z_offset)]
    return {
        "ok": True,
        "query": q,
        "pixel": best["pixel"],
        "xyz": xyz,
        "confidence": float(min(1.0, best["area"] / (1500.0 if q == "plate" else 300.0))),
        "area": best["area"],
        "n_candidates": len(candidates),
        "source": "color_plane",
        "camera_calib": True,
    }


def locate_color_in_image(image: np.ndarray, color: str, **kwargs: Any) -> dict[str, Any]:
    if "cam_pos" in kwargs and "cam_mat" in kwargs and "fovy_deg" in kwargs:
        return locate_in_image(image, color, **kwargs)
    return locate_in_image(
        image,
        color,
        cam_pos=np.array([0.45, 0.0, 0.35]),
        cam_mat=_front_cam_mat_fallback(),
        fovy_deg=45.0,
        **{k: v for k, v in kwargs.items() if k in {"table_z", "z_offset"}},
    )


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


def camera_verify_stack_or_place(
    image: np.ndarray,
    target: str,
    destination: str,
    *,
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    fovy_deg: float,
) -> dict[str, Any]:
    tgt = locate_in_image(image, target, cam_pos=cam_pos, cam_mat=cam_mat, fovy_deg=fovy_deg)
    dst = locate_in_image(image, destination, cam_pos=cam_pos, cam_mat=cam_mat, fovy_deg=fovy_deg)
    if not tgt.get("ok") or not dst.get("ok"):
        return {
            "ok": True,
            "success": False,
            "reason": "verify_not_seen",
            "target": {k: tgt.get(k) for k in ("ok", "reason", "xyz")},
            "destination": {k: dst.get(k) for k in ("ok", "reason", "xyz")},
            "source": "color_plane",
        }
    txy = np.asarray(tgt["xyz"][:2], dtype=float)
    dxy = np.asarray(dst["xyz"][:2], dtype=float)
    dist = float(np.linalg.norm(txy - dxy))
    thresh = 0.055 if destination == "plate" else 0.035
    return {
        "ok": True,
        "success": dist <= thresh,
        "xy_error": dist,
        "threshold": thresh,
        "target_xyz": tgt["xyz"],
        "destination_xyz": dst["xyz"],
        "source": "color_plane",
    }


def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Vectorized RGB uint8 → HSV with H in [0,180], S/V in [0,255] (OpenCV-compatible)."""
    arr = rgb.astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    v = maxc
    s = np.where(maxc > 1e-8, (maxc - minc) / np.maximum(maxc, 1e-8), 0.0)
    rc = (maxc - r) / np.maximum(maxc - minc, 1e-8)
    gc = (maxc - g) / np.maximum(maxc - minc, 1e-8)
    bc = (maxc - b) / np.maximum(maxc - minc, 1e-8)
    h = np.zeros_like(maxc)
    h = np.where((maxc == r) & (maxc != minc), (bc - gc), h)
    h = np.where((maxc == g) & (maxc != minc), 2.0 + (rc - bc), h)
    h = np.where((maxc == b) & (maxc != minc), 4.0 + (gc - rc), h)
    h = (h / 6.0) % 1.0
    hsv = np.stack([h * 180.0, s * 255.0, v * 255.0], axis=-1)
    return hsv


def _hsv_mask(img: np.ndarray, query: str) -> np.ndarray:
    hsv = _rgb_to_hsv(img)
    mask = np.zeros(hsv.shape[:2], dtype=bool)
    for lo, hi in _HSV_RANGES[query]:
        lo_a = np.array(lo, dtype=np.float32)
        hi_a = np.array(hi, dtype=np.float32)
        mask |= np.all((hsv >= lo_a) & (hsv <= hi_a), axis=-1)
    return mask


def _connected_centroids(mask: np.ndarray) -> list[tuple[float, float, int]]:
    """Simple 4-connected components → (cy, cx, area)."""
    visited = np.zeros_like(mask, dtype=bool)
    h, w = mask.shape
    out: list[tuple[float, float, int]] = []
    ys, xs = np.where(mask)
    index = {(int(y), int(x)) for y, x in zip(ys, xs, strict=False)}
    while index:
        y0, x0 = index.pop()
        stack = [(y0, x0)]
        cells: list[tuple[int, int]] = []
        visited[y0, x0] = True
        while stack:
            y, x = stack.pop()
            cells.append((y, x))
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    if (ny, nx) in index:
                        index.discard((ny, nx))
                    stack.append((ny, nx))
        area = len(cells)
        cy = sum(c[0] for c in cells) / area
        cx = sum(c[1] for c in cells) / area
        out.append((cy, cx, area))
    return out


def _front_cam_mat_fallback() -> np.ndarray:
    x_axis = np.array([0.0, 1.0, 0.0])
    y_axis = np.array([-0.8660254037844386, 0.0, 0.5])
    y_axis = y_axis / np.linalg.norm(y_axis)
    z_axis = np.cross(x_axis, y_axis)
    z_axis = z_axis / np.linalg.norm(z_axis)
    y_axis = np.cross(z_axis, x_axis)
    return np.column_stack([x_axis, y_axis, z_axis])
