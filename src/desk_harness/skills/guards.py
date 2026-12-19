"""Reject wrist-frame grasp arguments. Table metrology stays on the front camera."""

from __future__ import annotations

from typing import Any

WRIST_FRAME_ALIASES = frozenset(
    {
        "wrist",
        "raised",  # STT / mis-label for wrist cam
        "eye_in_hand",
        "eye-in-hand",
        "hand",
        "gripper_cam",
        "wrist_cam",
    }
)


def normalize_cam_token(value: Any) -> str:
    return str(value or "").strip().lower().replace(" ", "_")


def reject_non_front_pick_camera(camera: Any) -> dict[str, Any] | None:
    cam = normalize_cam_token(camera)
    if not cam or cam == "front":
        return None
    if cam in WRIST_FRAME_ALIASES:
        return wrist_pixel_error(declared=cam, via="pick.camera")
    return {
        "ok": False,
        "grasped": False,
        "holding": None,
        "reason": "pick_camera_must_be_front",
        "reachable": None,
        "camera": cam,
        "note": (
            "pick only accepts camera='front' (table-plane metrology). "
            "Do NOT pass wrist/raised. Re-call locate(camera='front', query=...) then pick."
        ),
    }


def wrist_pixel_frame_declared(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Detect wrist/raised pixel-frame claims on pick/place even if schema strips them."""
    for key in (
        "camera",
        "pixel_camera",
        "pixel_frame",
        "frame",
        "image",
        "source_camera",
        "pixel_units",
        "units",
    ):
        if key not in raw:
            continue
        token = normalize_cam_token(raw.get(key))
        if token in WRIST_FRAME_ALIASES:
            return wrist_pixel_error(declared=token, via=f"arg:{key}")
    # Nested hints some models invent: pixel_hint={"camera":"wrist","uv":[...]}
    hint = raw.get("pixel_hint")
    if isinstance(hint, dict):
        for key in ("camera", "frame", "units", "pixel_units"):
            token = normalize_cam_token(hint.get(key))
            if token in WRIST_FRAME_ALIASES:
                return wrist_pixel_error(declared=token, via=f"pixel_hint.{key}")
    return None


def wrist_pixel_error(*, declared: str, via: str) -> dict[str, Any]:
    return {
        "ok": False,
        "grasped": False,
        "holding": None,
        "reason": "wrist_pixels_forbidden_for_pick",
        "reachable": None,  # NOT unreachable — wrong camera frame for grasp metrology
        "declared_frame": declared,
        "via": via,
        "note": (
            f"Rejected: {via}={declared!r}. Grasp XYZ is measured on the FRONT camera, "
            "never wrist/raised. Wrist is for grasp confirmation only. "
            "Call locate(camera='front', query=...), then pick "
            "without camera='wrist'. Do NOT treat this as unreachable."
        ),
    }
