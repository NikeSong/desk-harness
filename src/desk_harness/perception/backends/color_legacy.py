"""Legacy HSV color grounding — NOT the main path for general agents.

Kept for ablation and old so101 color-cube regression only.
Skills must not import this module directly; go through Grounder factory.
"""

from __future__ import annotations

# Re-export geometry helpers used by measure / hybrid grounder.
from desk_harness.perception.color_plane import (  # noqa: F401
    NOMINAL_CUBE_SIZE,
    TABLE_Z,
    _hsv_mask,
    _rgb_to_hsv,
    camera_verify_stack_or_place,
    locate_color_in_image,
    locate_in_image,
    unproject_to_plane,
)
