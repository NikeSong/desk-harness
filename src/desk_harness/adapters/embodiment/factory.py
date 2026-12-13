from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import Embodiment
from .mock import MockEmbodiment
from .so101_mujoco import So101MujocoEmbodiment
from .so101_real import So101RealEmbodiment


def build_embodiment(robot_cfg: dict[str, Any], run_cfg: dict[str, Any], root: Path) -> Embodiment:
    adapter = robot_cfg.get("adapter") or robot_cfg.get("name")
    if adapter == "mock":
        return MockEmbodiment()
    if adapter in {"so101_mujoco", "so101"}:
        return So101MujocoEmbodiment(
            root,
            task=run_cfg.get("task", "place_red_in_plate"),
            images=bool(run_cfg.get("images", True)),
            mujoco_gl=str(run_cfg.get("mujoco_gl", "glfw")),
        )
    if adapter == "so101_real":
        return So101RealEmbodiment(robot_cfg, project_root=root)
    raise ValueError(f"Unknown embodiment adapter: {adapter}")
