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

    def grasped_object_names(self) -> list[str]:
        """Tactile/contact-style grasp feedback (not object GT poses)."""
        return []

    def body_position(self, name: str) -> np.ndarray:
        """Privileged GT pose — must not be used by fair perception skills."""
        raise NotImplementedError

    def camera_calibration(self, name: str) -> dict[str, Any]:
        """Known sensor calibration (extrinsics/intrinsics). Not object GT."""
        raise NotImplementedError
