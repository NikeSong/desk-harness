from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from .base import Embodiment


def _ensure_bench_on_path(root: Path) -> None:
    bench_src = root / "third_party" / "so101-benchmark" / "src"
    if str(bench_src) not in sys.path:
        sys.path.insert(0, str(bench_src))


def list_sim_worlds(project_root: Path) -> list[str]:
    """World ids shipped with the simulator. The agent does not name them."""
    _ensure_bench_on_path(project_root)
    from lerobot_env_so101.tasks.base import discover

    return sorted(discover())


def resolve_sim_task(project_root: Path, task: str | None) -> str:
    chosen = (task or "").strip()
    if chosen:
        return chosen
    names = list_sim_worlds(project_root)
    if not names:
        raise RuntimeError("No simulator world is available")
    return names[0]


class So101MujocoEmbodiment(Embodiment):
    """MuJoCo adapter. `task` is only which simulator world to load."""

    name = "so101_mujoco"

    def __init__(
        self,
        project_root: Path,
        task: str = "",
        *,
        images: bool = True,
        mujoco_gl: str = "glfw",
    ):
        task = resolve_sim_task(project_root, task)
        _ensure_bench_on_path(project_root)
        import os

        # macOS: glfw/cgl; Linux headless: osmesa/egl. Prefer explicit over SimConfig default (osmesa).
        os.environ["MUJOCO_GL"] = mujoco_gl
        from lerobot_env_so101.config import SimConfig
        from lerobot_env_so101.env import SO101Env

        cfg = SimConfig(images=images, render_backend=mujoco_gl if mujoco_gl in {"osmesa", "egl", "glfw"} else "glfw")
        self.env = SO101Env(task_id=task, cfg=cfg, render_mode="rgb_array")
        self._instruction = self.env.task_description
        self._last_info: dict[str, Any] = {}
        self._last_command_trace: dict[str, Any] | None = None

    def reset(self, *, seed: int | None = None) -> dict[str, Any]:
        obs, info = self.env.reset(seed=seed)
        self._instruction = self.env.task_description
        self._last_info = info
        return self._pack(obs)

    def reopen_episode(self) -> dict[str, Any]:
        """Clear episode done/timeout counters without relocating objects (console session continue).

        Intentionally avoids env.observe()/camera render — that path can wedge under live
        MJPEG + GL after a long run. Cameras refresh on the next harness get_obs().
        """
        env = self.env
        env.done = False
        env.step_index = 0
        env.data.time = 0.0
        # Light task counters only — avoid task_impl.reset (may be heavy / relocate).
        task = getattr(env, "task_impl", None)
        if task is not None:
            for attr, val in (("stable_steps", 0), ("lifted", False), ("grasped", False)):
                if hasattr(task, attr):
                    setattr(task, attr, val)
        self._last_info = {"is_success": False}
        # Proprio only — never call observe()/Renderer here (GL + MJPEG wedge).
        try:
            agent_pos = np.asarray(env.from_sim(env.data.qpos[env.qadr]), dtype=np.float32)
        except Exception:  # noqa: BLE001
            try:
                agent_pos = np.asarray(env.cfg.home_degrees, dtype=np.float32)
            except Exception:  # noqa: BLE001
                agent_pos = np.zeros(6, dtype=np.float32)
        return {
            "agent_pos": agent_pos,
            "pixels": {},
            "instruction": self._instruction,
        }

    def get_obs(self) -> dict[str, Any]:
        return self._pack(self.env.observe())

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        requested = np.asarray(action, dtype=np.float32).reshape(-1)[:6].copy()
        obs, reward, terminated, truncated, info = self.env.step(requested)
        measured = np.asarray(obs.get("agent_pos"), dtype=np.float32).reshape(-1)[:6]
        self._last_command_trace = {
            "requested": [float(x) for x in requested],
            "after_limits": [float(x) for x in requested],
            "sent": [float(x) for x in requested],
            "measured": [float(x) for x in measured],
            "joint_limit_clipped": False,
            "step_limit_clipped": False,
            "read_ok": True,
            "latency_s": 0.0,
        }
        self._last_info = info
        # Scene success, scene failure, and the recording horizon are not harness
        # episode ends. The instruction ends when the model calls done, or when
        # the harness step budget is exhausted.
        if terminated or truncated:
            try:
                self.env.done = False
            except Exception:  # noqa: BLE001
                pass
            terminated = False
            truncated = False
        return self._pack(obs), float(reward), bool(terminated), bool(truncated), info

    def home_action(self) -> np.ndarray:
        return np.asarray(self.env.cfg.home_degrees, dtype=np.float32)

    def close(self) -> None:
        self.env.close()

    def object_names(self) -> list[str]:
        return sorted(self.env.object_sizes.keys())

    def solve_ik(self, position_xyz: np.ndarray, gripper: float = 40.0) -> np.ndarray:
        from lerobot_env_so101.oracle import solve_ik

        q5 = solve_ik(self.env, np.asarray(position_xyz, dtype=float))
        action = self.env.from_sim(np.r_[q5, 0])
        action[5] = gripper
        return action.astype(np.float32)

    def end_effector_xyz(self) -> np.ndarray | None:
        transform = self.end_effector_transform()
        return None if transform is None else transform[:3, 3].copy()

    def end_effector_transform(self) -> np.ndarray | None:
        try:
            site = self.env.model.site("gripperframe").id
            transform = np.eye(4, dtype=float)
            transform[:3, :3] = np.asarray(self.env.data.site_xmat[site], dtype=float).reshape(3, 3)
            transform[:3, 3] = np.asarray(self.env.data.site_xpos[site], dtype=float).reshape(3)
            return transform
        except Exception:  # noqa: BLE001
            return None

    def forward_kinematics(self, joints_deg: np.ndarray) -> np.ndarray | None:
        """Gripper-frame pose for a joint vector. Restores the live sim state afterwards."""
        env = self.env
        saved = env.data.qpos.copy()
        try:
            q = env.to_sim(np.asarray(joints_deg, dtype=float).reshape(6))
            env.data.qpos[env.qadr] = q
            env.mj.mj_forward(env.model, env.data)
            return self.end_effector_transform()
        except Exception:  # noqa: BLE001
            return None
        finally:
            env.data.qpos[:] = saved
            env.mj.mj_forward(env.model, env.data)

    def last_command_trace(self) -> dict[str, Any] | None:
        if self._last_command_trace is None:
            return None
        return dict(self._last_command_trace)

    def grasped_object_names(self) -> list[str]:
        """Finger contact with free objects — proprioceptive, not pose GT."""
        try:
            names = [n for n in self.env.object_sizes if self.env.touching_robot(n)]
            return names
        except Exception:  # noqa: BLE001
            return []

    def body_position(self, name: str) -> np.ndarray:
        return self.env.object_position(name)

    def camera_calibration(self, name: str) -> dict[str, Any]:
        cam_id = self.env.model.camera(name).id
        fovy = float(self.env.model.cam_fovy[cam_id])
        return {
            "name": name,
            "pos": self.env.data.cam_xpos[cam_id].copy(),
            "mat": self.env.data.cam_xmat[cam_id].reshape(3, 3).copy(),
            "fovy_deg": fovy,
        }

    def ground_truth_success(self) -> bool:
        """Evaluator-only scorer. Never feed into the model context."""
        try:
            return bool(self.env.task_impl.evaluate(self.env).success)
        except Exception:  # noqa: BLE001
            return bool((self._last_info or {}).get("is_success"))

    def _pack(self, obs: dict[str, Any]) -> dict[str, Any]:
        return {
            "agent_pos": np.asarray(obs["agent_pos"], dtype=np.float32),
            "pixels": obs.get("pixels") or {},
            "instruction": self._instruction,
        }
