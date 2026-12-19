from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .base import Embodiment

_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

# One Feetech port per process — preview + run must not double-open the bus.
_SHARED_LOCK = threading.RLock()
_SHARED_ROBOT: Any = None
_SHARED_KEY: str | None = None
_SHARED_REFS = 0
_SHARED_KIN: Any = None


def _ensure_lerobot_on_path(project_root: Path) -> Path | None:
    """Prefer LEROBOT_ROOT, then sibling ../lerobot-main."""
    candidates: list[Path] = []
    env = (os.environ.get("LEROBOT_ROOT") or "").strip()
    if env:
        candidates.append(Path(env).expanduser())
    candidates.append(project_root.parent / "lerobot-main")
    candidates.append(Path.home() / "work" / "dev" / "lerobot-main")
    for root in candidates:
        src = root / "src"
        if (src / "lerobot").is_dir():
            s = str(src.resolve())
            if s not in sys.path:
                sys.path.insert(0, s)
            return root.resolve()
    return None


def _harden_bus(bus: Any) -> None:
    original = bus.write

    def write(*args: Any, **kwargs: Any) -> Any:
        kwargs["num_retry"] = max(int(kwargs.get("num_retry", 0) or 0), 8)
        return original(*args, **kwargs)

    bus.write = write
    if hasattr(bus, "set_timeout"):
        try:
            bus.set_timeout(50)
        except Exception:  # noqa: BLE001
            pass


class So101RealEmbodiment(Embodiment):
    """Real SO-101 follower via LeRobot Feetech bus + OpenCV cameras.

    Skills talk only to this interface — same tools as Mujoco. No privileged object GT.
    """

    name = "so101_real"

    def __init__(self, robot_cfg: dict[str, Any], *, project_root: Path | None = None):
        self.cfg = dict(robot_cfg or {})
        self.root = project_root or Path(".")
        self._lerobot_root = _ensure_lerobot_on_path(self.root)
        self._pos = np.asarray(
            self.cfg.get("home_degrees") or [0, -70, 70, 60, 0, 40], dtype=np.float32
        )
        self._connected = False
        self._robot: Any = None
        self._kin: Any = None
        self._last_command_trace: dict[str, Any] | None = None
        self._calib = self._load_calib()
        self._frames: dict[str, np.ndarray] = {}
        self._instruction = "real SO-101 desk"
        self._auto_connect = bool(self.cfg.get("auto_connect", True))

    def connect(self) -> None:
        global _SHARED_ROBOT, _SHARED_KEY, _SHARED_REFS
        if self._connected and self._robot is not None:
            return
        if self._lerobot_root is None:
            raise RuntimeError(
                "lerobot not found. Set LEROBOT_ROOT to your lerobot-main checkout "
                "(needs src/lerobot)."
            )
        try:
            from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
            from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
            from lerobot.robots.so_follower.so_follower import SO101Follower
        except ImportError as exc:
            raise RuntimeError(
                "Failed to import lerobot SO101Follower. "
                "Run the console with the lerobot venv (cv2/feetech installed)."
            ) from exc

        port = str(self.cfg.get("port") or os.environ.get("SO101_FOLLOWER_PORT") or "").strip()
        device_id = str(
            self.cfg.get("device_id")
            or os.environ.get("SO101_FOLLOWER_ID")
            or "follower_USB1081"
        ).strip()
        if not port:
            raise RuntimeError(
                "so101_real: set config/robots/so101_real.yaml `port` "
                "(e.g. /dev/cu.usbmodem5B421351081)"
            )
        key = f"{port}::{device_id}"

        with _SHARED_LOCK:
            if _SHARED_ROBOT is not None and _SHARED_KEY == key:
                self._robot = _SHARED_ROBOT
                self._connected = True
                _SHARED_REFS += 1
                self._kin = _SHARED_KIN
                self._refresh_state()
                return
            if _SHARED_ROBOT is not None and _SHARED_KEY != key:
                raise RuntimeError(
                    f"so101_real already connected to {_SHARED_KEY}; "
                    f"cannot open {key} in the same process."
                )

            cam_cfg: dict[str, Any] = {}
            raw_cams = self.cfg.get("cameras_opencv") or {
                "front": {"index": 0, "width": 640, "height": 360, "fps": 30},
                "wrist": {"index": 1, "width": 640, "height": 360, "fps": 30},
            }
            for name, c in raw_cams.items():
                cam_cfg[name] = OpenCVCameraConfig(
                    index_or_path=int(c.get("index", 0)),
                    width=int(c.get("width", 640)),
                    height=int(c.get("height", 360)),
                    fps=int(c.get("fps", 30)),
                )

            # Per-joint caps: gripper needs a larger step so empty jaws actually reach ~0°;
            # a uniform 12° cap left empty≈hold both stuck near 10–11° and broke grasp sensing.
            max_rel = self.cfg.get("max_relative_target_deg", 12.0)
            grip_rel = self.cfg.get("max_relative_target_gripper_deg", 40.0)
            if isinstance(max_rel, dict):
                max_relative_target: float | dict[str, float] | None = max_rel
            elif max_rel is None:
                max_relative_target = None
            else:
                base = float(max_rel)
                max_relative_target = {
                    "shoulder_pan": base,
                    "shoulder_lift": base,
                    "elbow_flex": base,
                    "wrist_flex": base,
                    "wrist_roll": base,
                    "gripper": float(grip_rel if grip_rel is not None else 40.0),
                }
            cfg = SO101FollowerConfig(
                port=port,
                id=device_id,
                cameras=cam_cfg,
                use_degrees=True,
                max_relative_target=max_relative_target,
                disable_torque_on_disconnect=bool(
                    self.cfg.get("disable_torque_on_disconnect", True)
                ),
                num_read_retries=int(self.cfg.get("num_read_retries", 4)),
            )
            robot = SO101Follower(cfg)
            _harden_bus(robot.bus)

            last: Exception | None = None
            for attempt in range(1, 4):
                try:
                    robot.connect(calibrate=False)
                    last = None
                    break
                except Exception as exc:  # noqa: BLE001
                    last = exc
                    try:
                        robot.bus.disconnect(False)
                    except Exception:  # noqa: BLE001
                        pass
                    time.sleep(0.45)
            if last is not None:
                raise RuntimeError(f"so101_real.connect failed on {port}: {last}") from last

            _SHARED_ROBOT = robot
            _SHARED_KEY = key
            _SHARED_REFS = 1
            self._robot = robot
            self._connected = True
            self._refresh_state()
            self._init_kinematics()

    def reset(self, *, seed: int | None = None) -> dict[str, Any]:
        del seed  # real desk is not reseeded
        if self._auto_connect and not self._connected:
            self.connect()
        if self._connected:
            # Real desk: do NOT force home on every episode — keep pose, just refresh sensors.
            self._refresh_state()
        else:
            self._pos = self.home_action()
            self._frames = {
                "front": np.zeros((360, 640, 3), dtype=np.uint8),
                "wrist": np.zeros((360, 640, 3), dtype=np.uint8),
            }
        return self.get_obs()

    def get_obs(self) -> dict[str, Any]:
        if self._auto_connect and not self._connected:
            self.connect()
        if self._connected:
            self._refresh_state()
        return {
            "agent_pos": self._pos.copy(),
            "pixels": {k: v.copy() for k, v in self._frames.items()},
            "instruction": self._instruction,
        }

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        if self._auto_connect and not self._connected:
            self.connect()
        requested = np.asarray(action, dtype=np.float32).reshape(-1)[:6].copy()
        after_limits = self._clamp_joint_limits(requested)
        sent = self._clamp(requested)
        joint_limit_clipped = bool(np.max(np.abs(after_limits - requested)) > 1e-3)
        step_limit_clipped = bool(np.max(np.abs(sent - after_limits)) > 1e-3)
        if not self._connected or self._robot is None:
            self._pos = sent
            self._last_command_trace = {
                "requested": [float(x) for x in requested],
                "after_limits": [float(x) for x in after_limits],
                "sent": [float(x) for x in sent],
                "measured": [float(x) for x in self._pos],
                "joint_limit_clipped": joint_limit_clipped,
                "step_limit_clipped": step_limit_clipped,
                "read_ok": True,
                "latency_s": 0.0,
            }
            return self.get_obs(), 0.0, False, False, {"is_success": False}
        goal = {f"{name}.pos": float(sent[i]) for i, name in enumerate(_JOINTS)}
        t0 = time.monotonic()
        read_ok = True
        err: str | None = None
        try:
            with _SHARED_LOCK:
                self._robot.send_action(goal)
                # Allow bus to settle a bit at control rate.
                hz = float(self.cfg.get("control_hz", 30) or 30)
                time.sleep(max(1.0 / max(hz, 1.0), 0.02))
                self._refresh_state()
        except Exception as exc:  # noqa: BLE001
            read_ok = False
            err = str(exc)
            self._last_command_trace = {
                "requested": [float(x) for x in requested],
                "after_limits": [float(x) for x in after_limits],
                "sent": [float(x) for x in sent],
                "measured": [float(x) for x in self._pos],
                "joint_limit_clipped": joint_limit_clipped,
                "step_limit_clipped": step_limit_clipped,
                "read_ok": False,
                "latency_s": float(time.monotonic() - t0),
                "error": err,
            }
            raise
        self._last_command_trace = {
            "requested": [float(x) for x in requested],
            "after_limits": [float(x) for x in after_limits],
            "sent": [float(x) for x in sent],
            "measured": [float(x) for x in self._pos],
            "joint_limit_clipped": joint_limit_clipped,
            "step_limit_clipped": step_limit_clipped,
            "read_ok": read_ok,
            "latency_s": float(time.monotonic() - t0),
        }
        return self.get_obs(), 0.0, False, False, {"is_success": False}

    def home_action(self) -> np.ndarray:
        return np.asarray(
            self.cfg.get("home_degrees") or [0, -70, 70, 60, 0, 40], dtype=np.float32
        )

    def close(self) -> None:
        global _SHARED_ROBOT, _SHARED_KEY, _SHARED_REFS, _SHARED_KIN
        with _SHARED_LOCK:
            if not self._connected:
                self._robot = None
                return
            _SHARED_REFS = max(0, int(_SHARED_REFS) - 1)
            self._connected = False
            self._robot = None
            # Keep the shared bus alive while preview/run hand off.
            if _SHARED_REFS > 0:
                return
            robot = _SHARED_ROBOT
            _SHARED_ROBOT = None
            _SHARED_KEY = None
            _SHARED_KIN = None
        if robot is not None:
            try:
                robot.disconnect()
            except Exception:  # noqa: BLE001
                try:
                    robot.bus.disconnect(False)
                except Exception:  # noqa: BLE001
                    pass

    def object_names(self) -> list[str]:
        return []

    def camera_image(self, name: str) -> np.ndarray | None:
        if self._connected:
            self._refresh_state()
        return self._frames.get(name)

    def solve_ik(
        self,
        position_xyz: np.ndarray,
        gripper: float = 40.0,
        *,
        prefer_topdown: bool = True,
        max_error_m: float | None = None,
        apply_step_limit: bool = False,
    ) -> np.ndarray:
        """Solve joints for TCP position. Raises if FK residual exceeds max_error_m.

        Always tries wrist-extended seeds first — desk tasks reach much better with
        wrist_flex near the upper range than with home-like folded wrists.
        prefer_topdown: light orientation preference (not a hard lock).
        """
        self._init_kinematics()
        if self._kin is None:
            raise RuntimeError(
                "so101_real.solve_ik: placo/URDF unavailable. "
                "Install placo and set urdf_path in so101_real.yaml."
            )
        target = np.asarray(position_xyz, dtype=float).reshape(3)
        tol = float(
            max_error_m
            if max_error_m is not None
            else (self.cfg.get("ik_error_max_m") or self.cfg.get("ik_error_warn_m") or 0.025)
        )
        q_now = self._pos.astype(float)
        seeds = self._ik_seeds(q_now)

        # (R_des or None, ori_weight). None → use seed's current FK orientation.
        ori_trials: list[tuple[np.ndarray | None, float]] = []
        if prefer_topdown:
            soft = float(self.cfg.get("ik_orientation_weight", 0.08) or 0.08)
            ori_trials.append((self._grasp_orientation_matrix(), soft))
            ori_trials.append((None, 0.03))  # keep seed orientation, position-first
            ori_trials.append((self._grasp_orientation_matrix(), 0.02))
        else:
            ori_trials.append((None, 0.03))
            T_now = np.asarray(
                self._kin.forward_kinematics(q_now), dtype=float
            ).reshape(4, 4)
            ori_trials.append((T_now[:3, :3].copy(), 0.05))

        best_q: np.ndarray | None = None
        best_err = float("inf")
        best_score = float("inf")
        best_wrist = -1e9
        for seed in seeds:
            T_seed = np.asarray(
                self._kin.forward_kinematics(seed.astype(float)), dtype=float
            ).reshape(4, 4)
            for R_des, ori_w in ori_trials:
                desired = np.eye(4, dtype=float)
                desired[:3, 3] = target
                desired[:3, :3] = T_seed[:3, :3] if R_des is None else R_des
                try:
                    q_sol = np.asarray(
                        self._kin.inverse_kinematics(
                            seed.astype(float),
                            desired,
                            position_weight=1.0,
                            orientation_weight=float(ori_w),
                        ),
                        dtype=float,
                    )
                except Exception:  # noqa: BLE001
                    continue
                out = q_sol.astype(np.float32)
                if len(out) < 6:
                    pad = self._pos.copy()
                    pad[: len(out)] = out
                    out = pad
                out[5] = float(gripper)
                out = self._clamp_joint_limits(out)
                T_sol = np.asarray(
                    self._kin.forward_kinematics(out.astype(float)), dtype=float
                ).reshape(4, 4)
                err = float(np.linalg.norm(T_sol[:3, 3] - target))
                wrist = float(out[3])  # wrist_flex — desk reach needs this unfolded
                # Folded-wrist sols often win on FK residual but leave jaws short /
                # camera on the object in real desk picks. Penalize wrist < ~80°.
                score = err + 0.02 * max(0.0, (80.0 - wrist) / 80.0)
                better = score + 1e-4 < best_score or (
                    abs(score - best_score) <= 1e-3 and wrist > best_wrist + 5.0
                )
                if better:
                    best_err = err
                    best_score = score
                    best_q = out
                    best_wrist = wrist

        assert best_q is not None
        if best_err > tol:
            raise RuntimeError(
                f"IK target {np.round(target, 3).tolist()} is unreachable "
                f"(error {best_err:.3f} m)"
            )
        if apply_step_limit:
            return self._clamp(best_q)
        return best_q.astype(np.float32)

    def _ik_seeds(self, q_now: np.ndarray) -> list[np.ndarray]:
        """Desk default: wrist-extended seeds first, then current/home."""
        home = np.asarray(
            self.cfg.get("home_degrees") or [0, -70, 70, 60, 0, 40], dtype=float
        )
        grip = float(q_now[5]) if len(q_now) > 5 else 40.0
        raw = self.cfg.get("ik_wrist_extended_seeds_deg")
        if isinstance(raw, list) and raw:
            extended = [np.asarray(s, dtype=float) for s in raw]
        else:
            # shoulder_pan, shoulder_lift, elbow_flex, wrist_flex≈extended, wrist_roll, grip
            extended = [
                np.array([0.0, -20.0, 30.0, 90.0, 0.0, grip], dtype=float),
                np.array([0.0, -10.0, 20.0, 90.0, 0.0, grip], dtype=float),
                np.array([0.0, 10.0, 10.0, 85.0, 0.0, grip], dtype=float),
                np.array([-8.0, 25.0, -10.0, 90.0, 0.0, grip], dtype=float),
                np.array([8.0, 25.0, -10.0, 90.0, 0.0, grip], dtype=float),
            ]
        seeds: list[np.ndarray] = []
        for s in extended:
            s = np.asarray(s, dtype=float).copy()
            if len(s) < 6:
                s = np.r_[s, grip]
            s[5] = grip
            # Aim wrist_flex toward table from current pan if useful.
            s[0] = float(np.clip(0.7 * float(q_now[0]) + 0.3 * float(s[0]), -120, 120))
            seeds.append(self._clamp_joint_limits(s.astype(np.float32)).astype(float))
        # Also: current pose but force wrist extended.
        q_force = q_now.astype(float).copy()
        q_force[3] = float(self.cfg.get("ik_wrist_flex_extended_deg") or 90.0)
        seeds.insert(0, self._clamp_joint_limits(q_force.astype(np.float32)).astype(float))
        seeds.append(q_now.astype(float))
        if float(np.linalg.norm(home[:5] - q_now[:5])) > 1.0:
            seeds.append(home)
        # De-dupe near-identical seeds.
        uniq: list[np.ndarray] = []
        for s in seeds:
            if all(float(np.linalg.norm(s[:5] - u[:5])) > 3.0 for u in uniq):
                uniq.append(s)
        return uniq

    def _grasp_orientation_matrix(self) -> np.ndarray:
        """Soft top-ish TCP rotation from home FK (not a hard lock)."""
        self._init_kinematics()
        assert self._kin is not None
        home = np.asarray(
            self.cfg.get("home_degrees") or [0, -70, 70, 60, 0, 40], dtype=float
        )
        T = np.asarray(self._kin.forward_kinematics(home), dtype=float).reshape(4, 4)
        return T[:3, :3].copy()

    def goto_cartesian(
        self,
        position_xyz: np.ndarray,
        gripper: float = 40.0,
        *,
        seconds: float = 1.0,
        prefer_topdown: bool = True,
        tol_m: float = 0.02,
    ) -> dict[str, Any]:
        """Iteratively re-solve IK and step until TCP is within tol_m (or raise).

        Aborts early when IK never solves or error stops improving — do not burn the
        full ``seconds`` budget on unreachable far-rim waypoints (was a major pick stall).
        """
        target = np.asarray(position_xyz, dtype=float).reshape(3)
        hz = float(self.cfg.get("control_hz", 30) or 30)
        budget = max(1, int(round(float(seconds) * hz)))
        # Re-plan every ~5 ticks so max_joint_step does not permanently truncate.
        chunk = max(1, int(round(hz * 0.12)))
        spent = 0
        last_err = float("inf")
        best_err = float("inf")
        no_solve_chunks = 0
        stagnant_chunks = 0
        q_goal = self._pos.copy()
        q_goal[5] = float(gripper)
        grip_tol = float(self.cfg.get("gripper_tol_deg") or 8.0)

        def _grip_ok() -> bool:
            return abs(float(self._pos[5]) - float(gripper)) <= grip_tol

        def _fail() -> None:
            tag = "approach_short" if last_err <= 0.08 else "unreachable"
            raise RuntimeError(
                f"IK target {np.round(target, 3).tolist()} is {tag} "
                f"(error {last_err:.3f} m, gripper={float(self._pos[5]):.1f}->{float(gripper):.1f})"
            )

        while spent < budget:
            ee = self.end_effector_xyz()
            if ee is not None:
                last_err = float(np.linalg.norm(np.asarray(ee, dtype=float) - target))
                if last_err <= tol_m and _grip_ok():
                    return {"ok": True, "error_m": last_err, "steps": spent}
            solved = False
            for topdown, max_err in (
                (prefer_topdown, max(tol_m * 2.0, 0.035)),
                (False, max(tol_m * 2.5, 0.045)),
            ):
                try:
                    q_goal = self.solve_ik(
                        target,
                        gripper=gripper,
                        prefer_topdown=topdown,
                        max_error_m=max_err,
                        apply_step_limit=False,
                    )
                    solved = True
                    break
                except RuntimeError:
                    continue
            if not solved:
                # Hold TCP joints; still drive gripper to the commanded opening.
                q_goal = self._pos.copy()
                no_solve_chunks += 1
                # Unreachable: no point idling for the rest of ``seconds``.
                if no_solve_chunks >= 2 and last_err > max(float(tol_m) * 2.0, 0.04):
                    _fail()
            else:
                no_solve_chunks = 0
            q_goal[5] = float(gripper)
            start = self._pos.copy()
            n = min(chunk, budget - spent)
            for i in range(1, n + 1):
                t = i / n
                blend = t * t * (3.0 - 2.0 * t)
                action = start + blend * (q_goal - start)
                action[5] = float(gripper)
                self.step(action.astype(np.float32))
                spent += 1
            ee = self.end_effector_xyz()
            if ee is not None:
                last_err = float(np.linalg.norm(np.asarray(ee, dtype=float) - target))
                if last_err < best_err - 0.002:
                    best_err = last_err
                    stagnant_chunks = 0
                else:
                    stagnant_chunks += 1
                # Progress stalled far from target — fall through to caller fallbacks.
                if (
                    stagnant_chunks >= 4
                    and last_err > max(float(tol_m) * 2.0, 0.045)
                    and spent >= int(0.35 * budget)
                ):
                    _fail()
        ee = self.end_effector_xyz()
        if ee is not None:
            last_err = float(np.linalg.norm(np.asarray(ee, dtype=float) - target))
        # Soft accept used to be ≤5cm and systematically left jaws 2–3cm short of desk objects.
        pos_ok = last_err <= max(float(tol_m) * 1.5, 0.022)
        if pos_ok and _grip_ok():
            return {"ok": True, "error_m": last_err, "steps": spent}
        if pos_ok:
            # Position ok but gripper lagging — keep closing briefly (not full leftover budget).
            grip_budget = min(budget - spent, max(1, int(round(0.8 * hz))))
            for _ in range(grip_budget):
                if _grip_ok():
                    break
                hold = self._pos.copy()
                hold[5] = float(gripper)
                self.step(hold)
                spent += 1
            if _grip_ok() or abs(float(self._pos[5]) - float(gripper)) < 15.0:
                return {"ok": True, "error_m": last_err, "steps": spent}
        _fail()
        raise AssertionError("unreachable")  # pragma: no cover

    def end_effector_xyz(self) -> np.ndarray | None:
        T = self.end_effector_transform()
        return None if T is None else T[:3, 3].copy()

    def end_effector_transform(self) -> np.ndarray | None:
        """4x4 TCP pose in base frame (FK), or None if kinematics unavailable."""
        return self.forward_kinematics(self._pos)

    def forward_kinematics(self, joints_deg: np.ndarray) -> np.ndarray | None:
        """Gripper-frame pose for a joint vector. Does not move the robot."""
        self._init_kinematics()
        if self._kin is None:
            return None
        q = np.asarray(joints_deg, dtype=float).reshape(-1)
        return np.asarray(self._kin.forward_kinematics(q), dtype=float).reshape(4, 4)

    def last_command_trace(self) -> dict[str, Any] | None:
        if self._last_command_trace is None:
            return None
        return dict(self._last_command_trace)

    def ground_truth_success(self) -> bool:
        return False

    def camera_calibration(self, name: str) -> dict[str, Any]:
        c = dict(self._calib.get(name) or {})
        mode = str(c.get("mode") or "static").strip().lower()
        fovy = float(c.get("fovy_deg") or (65.0 if name == "wrist" else 45.0))

        if name == "wrist" and mode in {"eye_in_hand", "eye-in-hand", "relative"}:
            live = self._wrist_calib_from_fk(c, fovy_deg=fovy)
            if live is not None:
                return live
            # FK missing: still better than the old static [0.2,0,0.15] placeholder.
            # Fall through to static fields if present.

        if c.get("pos") is not None and c.get("mat") is not None and mode == "static":
            return {
                "name": name,
                "pos": np.asarray(c["pos"], dtype=float).reshape(3),
                "mat": np.asarray(c["mat"], dtype=float).reshape(3, 3),
                "fovy_deg": fovy,
                "mode": "static",
                "source": c.get("source"),
            }

        # Seeed / so101-benchmark defaults (打磨院标准).
        defaults = {
            "front": {
                "pos": np.array([0.45, 0.0, 0.35]),
                "mat": np.array(
                    [
                        [0.0, -0.8660254038, 0.5],
                        [1.0, 0.0, 0.0],
                        [0.0, 0.5, 0.8660254038],
                    ]
                ),
                "fovy_deg": 45.0,
                "mode": "static",
                "source": "so101-benchmark/common.xml",
            },
            "wrist": {
                # Relative Seeed mount expressed as TCP→cam; without FK use identity TCP@home guess.
                "pos": np.array([-0.0104, 0.07167, -0.0949]),
                "mat": np.array(
                    [
                        [-1.0, 0.0, 0.0],
                        [0.0, 0.906307787, 0.422618262],
                        [0.0, 0.422618262, -0.906307787],
                    ]
                ),
                "fovy_deg": 65.0,
                "mode": "static_fallback",
                "source": "so101-benchmark/wrist_camera.xml (Seeed, no FK)",
            },
        }
        d = defaults.get(name, defaults["front"])
        return {"name": name, **d}

    def _wrist_calib_from_fk(
        self, c: dict[str, Any], *, fovy_deg: float
    ) -> dict[str, Any] | None:
        """World wrist-cam pose = T_world_tcp @ T_tcp_cam (Seeed eye-in-hand)."""
        T_world_tcp = self.end_effector_transform()
        if T_world_tcp is None:
            return None
        pos_tcp = np.asarray(
            c.get("pos")
            or [-0.010399996265, 0.07167023823, -0.094904774355],
            dtype=float,
        ).reshape(3)
        mat_tcp = np.asarray(
            c.get("mat")
            or [
                [-1.0, 0.0, 0.0],
                [0.0, 0.906307787, 0.422618262],
                [0.0, 0.422618262, -0.906307787],
            ],
            dtype=float,
        ).reshape(3, 3)
        T_tcp_cam = np.eye(4)
        T_tcp_cam[:3, :3] = mat_tcp
        T_tcp_cam[:3, 3] = pos_tcp
        T_world_cam = T_world_tcp @ T_tcp_cam
        return {
            "name": "wrist",
            "pos": T_world_cam[:3, 3].copy(),
            "mat": T_world_cam[:3, :3].copy(),
            "fovy_deg": float(fovy_deg),
            "mode": "eye_in_hand",
            "parent_frame": str(c.get("parent_frame") or "gripper_frame_link"),
            "tcp_xyz": T_world_tcp[:3, 3].copy(),
            "source": c.get("source") or "seeed_eye_in_hand",
        }

    def _goto(self, target: np.ndarray, *, seconds: float = 1.0) -> None:
        if not self._connected or self._robot is None:
            self._pos = np.asarray(target, dtype=np.float32)
            return
        start = self._pos.copy()
        goal = self._clamp(np.asarray(target, dtype=np.float32))
        steps = max(1, int(round(seconds * float(self.cfg.get("control_hz", 30) or 30))))
        for i in range(1, steps + 1):
            t = i / steps
            blend = t * t * (3 - 2 * t)
            action = start + blend * (goal - start)
            self.step(action)

    def read_drive_feedback(self, motor: str = "gripper") -> dict[str, Any] | None:
        """Signed Present_Load and Present_Current. Current is phase current in mA."""
        load = self._read_motor_register("Present_Load", motor)
        current_raw = self._read_motor_register("Present_Current", motor)
        if load is None and current_raw is None:
            return None
        current_signed = None
        current_ma = None
        if current_raw is not None:
            raw = int(current_raw)
            # This lerobot table does not sign-decode Present_Current. Bit 15 is direction.
            if raw < 0:
                current_signed = float(raw)
            elif raw & 0x8000:
                current_signed = float(-(raw & 0x7FFF))
            else:
                current_signed = float(raw)
            current_ma = float(current_signed) * 6.5
        return {
            "motor": motor,
            "present_load": None if load is None else float(load),
            "present_current_raw": None if current_signed is None else float(current_signed),
            "present_current_ma": current_ma,
        }

    def _read_motor_register(self, name: str, motor: str) -> float | None:
        if not self._connected or self._robot is None:
            return None
        bus = getattr(self._robot, "bus", None)
        if bus is None or not hasattr(bus, "read"):
            return None
        try:
            with _SHARED_LOCK:
                val = bus.read(name, motor, normalize=False, num_retry=0)
            if val is None:
                return None
            v = int(val)
            if name == "Present_Load" and v >= 1024:
                return float(-(v - 1024))
            return float(v)
        except Exception:  # noqa: BLE001
            return None

    def read_gripper_load(self) -> float | None:
        """Signed Feetech Present_Load for the gripper motor (None if unavailable).

        Magnitude rises when the jaw pushes against an object even if position
        still reaches a near-closed angle on a thin or soft object.
        """
        if not self._connected or self._robot is None:
            return None
        bus = getattr(self._robot, "bus", None)
        if bus is None:
            return None
        try:
            with _SHARED_LOCK:
                # Prefer sequential read — Feetech protocol 1 has no Sync Read.
                # num_retry=0: close-loop samples often; retries were a major pick stall.
                if hasattr(bus, "read"):
                    val = bus.read("Present_Load", "gripper", normalize=False, num_retry=0)
                elif hasattr(bus, "sync_read"):
                    raw = bus.sync_read(
                        "Present_Load", "gripper", normalize=False, num_retry=0
                    )
                    val = raw.get("gripper") if isinstance(raw, dict) else raw
                else:
                    return None
            if val is None:
                return None
            v = int(val)
            # Feetech: 0..1023 one direction, 1024..2047 opposite.
            if v >= 1024:
                return float(-(v - 1024))
            return float(v)
        except Exception:  # noqa: BLE001
            return None

    def _refresh_state(self) -> None:
        assert self._robot is not None
        # Serialize bus + camera reads across preview stream / skill steps.
        with _SHARED_LOCK:
            obs = self._robot.get_observation()
            self._pos = np.asarray(
                [float(obs[f"{name}.pos"]) for name in _JOINTS], dtype=np.float32
            )
            frames: dict[str, np.ndarray] = {}
            for name in self.cfg.get("cameras") or ["front", "wrist"]:
                if name in obs and isinstance(obs[name], np.ndarray):
                    frames[name] = np.asarray(obs[name])
            if frames:
                self._frames = frames

    def _clamp_joint_limits(self, action: np.ndarray) -> np.ndarray:
        limits = self.cfg.get("joint_limits_deg")
        out = np.asarray(action, dtype=np.float32).copy()
        if limits:
            for i, (lo, hi) in enumerate(limits):
                if i < len(out):
                    out[i] = float(np.clip(out[i], lo, hi))
        return out

    def _clamp(self, action: np.ndarray) -> np.ndarray:
        """Per-tick safety: joint limits + max step from current pose."""
        max_step = float(self.cfg.get("max_joint_step_deg", 15))
        out = self._clamp_joint_limits(action)
        delta = np.clip(out - self._pos, -max_step, max_step)
        out = self._pos + delta
        return out.astype(np.float32)

    def _load_calib(self) -> dict[str, Any]:
        rel = self.cfg.get("camera_calib_dir") or "config/calib/so101_real"
        path = self.root / rel / "cameras.yaml"
        if not path.exists():
            return {}
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    def _init_kinematics(self) -> None:
        global _SHARED_KIN
        if self._kin is not None:
            return
        if _SHARED_KIN is not None:
            self._kin = _SHARED_KIN
            return
        try:
            from lerobot.model.kinematics import RobotKinematics
        except Exception:  # noqa: BLE001
            return
        urdf = self._resolve_urdf()
        if urdf is None:
            return
        try:
            kin = RobotKinematics(
                urdf_path=str(urdf),
                target_frame_name=str(
                    self.cfg.get("ik_target_frame") or "gripper_frame_link"
                ),
                joint_names=list(_JOINTS),
            )
            self._kin = kin
            _SHARED_KIN = kin
        except Exception:  # noqa: BLE001
            self._kin = None

    def _resolve_urdf(self) -> Path | None:
        raw = (self.cfg.get("urdf_path") or os.environ.get("SO101_URDF") or "").strip()
        candidates: list[Path] = []
        if raw:
            candidates.append(Path(raw).expanduser())
        # RynnRCP / local copies with absolute mesh paths preferred.
        candidates.append(Path("/tmp/so101_kin_abs.urdf"))
        if self._lerobot_root is not None:
            candidates.append(self._lerobot_root / "SO101" / "so101_new_calib.urdf")
        rynn = (
            Path.home()
            / "work/dev/RynnRCP/RynnRCP/robots/meta_quest3/rynnrcp_robot_meta_quest3/models"
        )
        # Build abs-mesh urdf on the fly if needed.
        src = rynn / "so101.urdf"
        if src.exists() and not Path("/tmp/so101_kin_abs.urdf").exists():
            try:
                import re

                text = src.read_text(encoding="utf-8")
                text = re.sub(
                    r'filename="assets/([^"]+)"',
                    lambda m: f'filename="{(rynn / "assets" / "so101" / m.group(1)).resolve()}"',
                    text,
                )
                Path("/tmp/so101_kin_abs.urdf").write_text(text, encoding="utf-8")
                candidates.insert(0, Path("/tmp/so101_kin_abs.urdf"))
            except Exception:  # noqa: BLE001
                pass
        for p in candidates:
            if p.is_file():
                return p
        return None

