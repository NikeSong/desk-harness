"""Map pixels between the image the model sees and the camera buffer.

The model must report pixel_hint in the attached FRONT image only.
If that JPEG is downscaled, the harness applies the fixed scale — the model does not.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageDraw


def displayed_size(width: int, height: int, max_side: int) -> tuple[int, int]:
    """Size after the same downscale used for the vision JPEG."""
    width = max(1, int(width))
    height = max(1, int(height))
    longest = max(width, height)
    cap = max(1, int(max_side))
    scale = min(1.0, float(cap) / float(longest))
    if scale < 1.0:
        return max(1, int(width * scale)), max(1, int(height * scale))
    return width, height


def scale_xy(
    u: float,
    v: float,
    src_wh: tuple[int, int],
    dst_wh: tuple[int, int],
) -> tuple[float, float]:
    sw, sh = src_wh
    dw, dh = dst_wh
    return float(u) * float(dw) / float(sw), float(v) * float(dh) / float(sh)


def map_model_pixels(
    args: dict[str, Any] | None,
    *,
    sent_wh: tuple[int, int],
    native_wh: tuple[int, int],
) -> dict[str, Any]:
    """Copy tool args, scaling pixel_hint / box_hint from seen image → camera buffer."""
    out = dict(args or {})
    if sent_wh == native_wh:
        return out
    hint = out.get("pixel_hint")
    if isinstance(hint, (list, tuple)) and len(hint) >= 2:
        try:
            u, v = scale_xy(float(hint[0]), float(hint[1]), sent_wh, native_wh)
        except (TypeError, ValueError):
            u = v = None
        if u is not None:
            out["pixel_hint"] = [u, v]
    box = out.get("box_hint_xywh")
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        try:
            x, y = scale_xy(float(box[0]), float(box[1]), sent_wh, native_wh)
            bw = float(box[2]) * float(native_wh[0]) / float(sent_wh[0])
            bh = float(box[3]) * float(native_wh[1]) / float(sent_wh[1])
        except (TypeError, ValueError):
            x = None
        if x is not None:
            out["box_hint_xywh"] = [x, y, bw, bh]
    return out


def front_only_images(images: dict[str, Any] | None) -> dict[str, Any] | None:
    """Pointing uses the main camera. Never attach wrist (or any other) frame."""
    if not images or "front" not in images:
        return None
    return {"front": images["front"]}


def prepare_front_image(arr: Any, *, max_side: int) -> Image.Image:
    """Downscale the FRONT frame and draw u/v ticks in that image's pixel space."""
    img = Image.fromarray(np.asarray(arr, dtype=np.uint8)[:, :, :3])
    w, h = img.size
    sw, sh = displayed_size(w, h, max_side)
    if (sw, sh) != (w, h):
        img = img.resize((sw, sh), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(img)
    step = 64
    for u in range(0, sw, step):
        draw.line([(u, 0), (u, 10)], fill=(220, 30, 30), width=2)
        draw.text((min(u + 2, sw - 24), 12), str(u), fill=(220, 30, 30))
    for v in range(0, sh, step):
        draw.line([(0, v), (10, v)], fill=(20, 150, 40), width=2)
        draw.text((12, min(v + 1, sh - 12)), str(v), fill=(20, 140, 40))
    draw.text((sw - 72, sh - 14), f"{sw}x{sh}", fill=(220, 30, 30))
    return img
