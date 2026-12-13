from __future__ import annotations

from typing import Any

import numpy as np

from .base import Embodiment


class MockEmbodiment(Embodiment):
    name = "mock"

    def __init__(self):
        self._pos = np.zeros(6, dtype=np.float32)
        self._step = 0

    def reset(self, *, seed: int | None = None) -> dict[str, Any]:
        self._pos = self.home_action()
        self._step = 0
        return self.get_obs()

    def get_obs(self) -> dict[str, Any]:
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[..., 1] = 80
        return {
            "agent_pos": self._pos.copy(),
            "pixels": {"front": img, "wrist": img},
            "instruction": "mock task",
        }

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self._pos = np.asarray(action, dtype=np.float32)
        self._step += 1
        done = self._step >= 5
        return self.get_obs(), 0.0, done, False, {"is_success": done}

    def home_action(self) -> np.ndarray:
        return np.array([0, -90, 90, 90, 0, 40], dtype=np.float32)

    def object_names(self) -> list[str]:
        return ["red", "plate"]

    def body_position(self, name: str) -> np.ndarray:
        if name == "plate":
            return np.array([0.2, 0.0, 0.01], dtype=float)
        return np.array([0.2, 0.05, 0.02], dtype=float)

    def solve_ik(self, position_xyz: np.ndarray, gripper: float = 40.0) -> np.ndarray:
        action = self.home_action()
        action[5] = gripper
        return action

    def camera_calibration(self, name: str) -> dict:
        return {
            "name": name,
            "pos": np.array([0.45, 0.0, 0.35]),
            "mat": np.eye(3),
            "fovy_deg": 45.0,
        }

    def ground_truth_success(self) -> bool:
        return self._step >= 5
