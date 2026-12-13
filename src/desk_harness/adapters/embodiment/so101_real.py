from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .base import Embodiment


class So101RealEmbodiment(Embodiment):
    """Real SO-101 follower stub with the same interface as simulation.

    Wire Feetech/LeRobot drivers in connect(); until then methods raise clearly.
    Safety: joint limits + max step clamp from robot yaml.
    """

    name = "so101_real"

    def __init__(self, robot_cfg: dict[str, Any], *, project_root: Path | None = None):
        self.cfg = robot_cfg
        self.root = project_root or Path(".")
        self._pos = np.asarray(robot_cfg.get("home_degrees") or [0, -70, 70, 60, 0, 40], dtype=np.float32)
        self._connected = False
        self._calib = self._load_calib()
        self._frames: dict[str, np.ndarray] = {}
        self._instruction = ""

    def connect(self) -> None:
        # Placeholder for real driver init (LeRobot SO101Follower, etc.)
        raise NotImplementedError(
            "so101_real.connect(): plug in Feetech/LeRobot follower here. "
            "Interface is ready; hardware path intentionally explicit."
        )

    def reset(self, *, seed: int | None = None) -> dict[str, Any]:
        if not self._connected:
            # Soft mode for unit tests / dry-run: stay at home without motors.
            self._pos = self.home_action()
            self._frames = {
                "front": np.zeros((480, 640, 3), dtype=np.uint8),
                "wrist": np.zeros((480, 640, 3), dtype=np.uint8),
            }
        return self.get_obs()

    def get_obs(self) -> dict[str, Any]:
        return {
            "agent_pos": self._pos.copy(),
            "pixels": {k: v.copy() for k, v in self._frames.items()},
            "instruction": self._instruction,
        }

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        action = self._clamp(np.asarray(action, dtype=np.float32))
        if self._connected:
            raise NotImplementedError("so101_real.step(): send clamped action to follower")
        self._pos = action
        return self.get_obs(), 0.0, False, False, {"is_success": False}

    def home_action(self) -> np.ndarray:
        return np.asarray(self.cfg.get("home_degrees") or [0, -70, 70, 60, 0, 40], dtype=np.float32)

    def camera_calibration(self, name: str) -> dict[str, Any]:
        if name in self._calib:
            c = self._calib[name]
            return {
                "name": name,
                "pos": np.asarray(c["pos"], dtype=float),
                "mat": np.asarray(c["mat"], dtype=float).reshape(3, 3),
                "fovy_deg": float(c.get("fovy_deg", 45)),
            }
        # Safe default matching sim front cam until real calib YAML is filled.
        return {
            "name": name,
            "pos": np.array([0.45, 0.0, 0.35]),
            "mat": np.eye(3),
            "fovy_deg": 45.0,
        }

    def solve_ik(self, position_xyz: np.ndarray, gripper: float = 40.0) -> np.ndarray:
        raise NotImplementedError(
            "so101_real.solve_ik(): use the same SO-101 kinematic IK as sim "
            "(share oracle.solve_ik with a kinematic-only model) before enabling motors."
        )

    def ground_truth_success(self) -> bool:
        return False

    def _clamp(self, action: np.ndarray) -> np.ndarray:
        limits = self.cfg.get("joint_limits_deg")
        max_step = float(self.cfg.get("max_joint_step_deg", 15))
        out = action.copy()
        delta = np.clip(out - self._pos, -max_step, max_step)
        out = self._pos + delta
        if limits:
            for i, (lo, hi) in enumerate(limits):
                if i < len(out):
                    out[i] = float(np.clip(out[i], lo, hi))
        return out.astype(np.float32)

    def _load_calib(self) -> dict[str, Any]:
        rel = self.cfg.get("camera_calib_dir") or "config/calib/so101_real"
        path = self.root / rel / "cameras.yaml"
        if not path.exists():
            return {}
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
