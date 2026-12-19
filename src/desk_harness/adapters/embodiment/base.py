from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class Embodiment(ABC):
    """Single swap point for robot bodies. Skills only talk to this interface."""

    name: str

    @abstractmethod
    def reset(self, *, seed: int | None = None) -> dict[str, Any]:
        ...

    @abstractmethod
    def get_obs(self) -> dict[str, Any]:
        ...

    @abstractmethod
    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        ...

    @abstractmethod
    def home_action(self) -> np.ndarray:
        ...

    def close(self) -> None:
        return None

    # Optional geometry helpers used by skills (may raise if unsupported)
    def object_names(self) -> list[str]:
        return []

    def camera_image(self, name: str) -> np.ndarray | None:
        pixels = (self.get_obs().get("pixels") or {})
        return pixels.get(name)

    def solve_ik(self, position_xyz: np.ndarray, gripper: float = 40.0) -> np.ndarray:
        raise NotImplementedError

    def end_effector_xyz(self) -> np.ndarray | None:
        """Current gripper-frame position in base frame, if available."""
        return None

    def end_effector_transform(self) -> np.ndarray | None:
        """4x4 gripper-frame pose in the base frame, if available."""
        return None

    def forward_kinematics(self, joints_deg: np.ndarray) -> np.ndarray | None:
        """Gripper-frame pose for a joint vector. Does not move the robot."""
        del joints_deg
        return None

    def last_command_trace(self) -> dict[str, Any] | None:
        """Last requested / sent / measured joint command, if the adapter records it."""
        return None

    def read_drive_feedback(self, motor: str = "gripper") -> dict[str, Any] | None:
        """Present_Load and Present_Current for one motor, if the bus exposes them."""
        del motor
        return None

    def grasped_object_names(self) -> list[str]:
        """Tactile/contact-style grasp feedback (not object GT poses)."""
        return []

    def body_position(self, name: str) -> np.ndarray:
        """Privileged GT pose — must not be used by fair perception skills."""
        raise NotImplementedError

    def camera_calibration(self, name: str) -> dict[str, Any]:
        """Known sensor calibration (extrinsics/intrinsics). Not object GT."""
        raise NotImplementedError
