"""Cartesian execution, reach checks, contact cues, and motion-fault notes."""

from __future__ import annotations

from typing import Any

import numpy as np

from desk_harness.perception.track import LiveBoxTrack
from desk_harness.skills.notes import MOTION_NOTES as _MOTION_NOTES


class MotionOps:
    def _append_drive_sample(self, loads: list[float], currents: list[float]) -> None:
        sample = self.capabilities.read_drive_feedback()
        if not sample.get("ok"):
            return
        if sample.get("present_load") is not None:
            loads.append(float(sample["present_load"]))
        if sample.get("present_current_ma") is not None:
            currents.append(float(sample["present_current_ma"]))

    def _sample_drive_baseline(self) -> None:
        self._drive_baseline_load = []
        self._drive_baseline_current = []
        self._drive_close_load = []
        self._drive_close_current = []
        for _ in range(4):
            self._append_drive_sample(self._drive_baseline_load, self._drive_baseline_current)

    def _sample_drive_close(self) -> None:
        self._append_drive_sample(self._drive_close_load, self._drive_close_current)

    def _judge_pick_contact(self, measured_deg: float | None) -> dict[str, Any]:
        if self._drive_baseline_load and self._drive_baseline_current:
            self.capabilities.set_drive_baseline(
                self._drive_baseline_load, self._drive_baseline_current
            )
        diagnosis = self.capabilities.diagnose_last_command()
        return self.capabilities.judge_grasp(
            command_deg=0.0,
            measured_deg=measured_deg,
            load_samples=self._drive_close_load or None,
            current_samples=self._drive_close_current or None,
            diagnosis=diagnosis if diagnosis.get("reason") not in {None, "no_command_trace"} else None,
        )

    def _fault_from_diagnosis(self, diagnosis: dict[str, Any]) -> dict[str, Any] | None:
        reason = str(diagnosis.get("reason") or "")
        if reason not in {"comm_fault", "comm_delay", "joint_limit", "tracking_stall"}:
            return None
        return {
            "ok": False,
            "reason": reason,
            "reachable": None if reason.startswith("comm_") else True,
            "motion": diagnosis,
            "note": _MOTION_NOTES[reason],
        }

    def _classify_motion_failure(self, exc: Exception, *, tool: str) -> dict[str, Any]:
        msg = str(exc)
        low = msg.lower()
        diagnosis = self.capabilities.diagnose_last_command()
        diag_reason = str(diagnosis.get("reason") or "")
        reason = f"{tool}_failed"
        reachable: bool | None = True
        if diag_reason in {"comm_fault", "comm_delay"}:
            reason = diag_reason
            reachable = None
        elif "target_lost" in low:
            reason = "target_lost"
        elif "ik disabled" in low:
            reason = "ik_disabled"
            reachable = False
        elif "approach_short" in low:
            reason = "approach_short"
        elif diag_reason in {
            "ik_unsolved",
            "ik_residual",
            "joint_limit",
            "step_limit",
            "tracking_stall",
        }:
            reason = diag_reason
            reachable = not (diag_reason.startswith("ik_") or diag_reason == "joint_limit")
        elif "unreachable" in low or "ik" in low:
            err_m = None
            try:
                import re

                matched = re.search(r"error\s+([0-9.]+)\s*m", low)
                if matched:
                    err_m = float(matched.group(1))
            except Exception:  # noqa: BLE001
                err_m = None
            reason = "ik_residual" if err_m is not None and err_m <= 0.08 else "ik_unsolved"
            reachable = False
        note = _MOTION_NOTES.get(reason)
        if note is None:
            note = (
                f"{tool} failed for a reason other than inverse kinematics or communication "
                f"({msg}). Inspect the cameras, then retry with a distinct strategy."
            )
        elif reason == "approach_short":
            note = f"{note} ({msg})"
        return {
            "reason": reason,
            "note": note,
            "reachable": reachable,
            "error": msg,
            "diagnosis": diagnosis,
        }

    def _bump_fail(self, query: str) -> None:
        key = query.strip().lower()
        with self._state_lock:
            self._fail_streak[key] = int(self._fail_streak.get(key, 0)) + 1

    def _workspace_aabb(self) -> dict[str, tuple[float, float]]:
        ws = self.robot_cfg.get("workspace_xyz") or {
            "x": [0.10, 0.30],
            "y": [-0.15, 0.15],
            "z": [0.0, 0.16],
        }
        return {k: (float(v[0]), float(v[1])) for k, v in ws.items()}

    def _assess_reachability(self, xyz: np.ndarray) -> dict[str, Any]:
        """AABB + IK probe so the model sees envelope / limit failures explicitly."""
        p = np.asarray(xyz, dtype=float).reshape(3)
        aabb = self._workspace_aabb()
        inside = True
        margins: dict[str, float] = {}
        for i, axis in enumerate(("x", "y", "z")):
            lo, hi = aabb[axis]
            margins[axis] = float(min(p[i] - lo, hi - p[i]))
            if not (lo <= p[i] <= hi):
                inside = False
        near_edge = (not inside) or min(margins.values()) < 0.05
        cfg = self.robot_cfg.get("wrist_cam_clearance_m") or {}
        approach_z = float(cfg.get("approach_z", 0.13))
        lead_x = float(cfg.get("lead_x", -0.015))
        nudge_x = float(cfg.get("grasp_nudge_x", 0.0))
        approach = p + np.array([lead_x, 0.0, approach_z])
        grasp_p = p + np.array([nudge_x, 0.0, 0.0])
        ik_grasp = self._probe_ik(grasp_p)
        ik_approach = self._probe_ik(approach)
        # Gate on TABLE grasp IK only. High approach often fails at the far rim while
        # the table grasp still solves — treating that as unreachable made GLM give up.
        far_outside = False
        if not inside:
            for i, axis in enumerate(("x", "y", "z")):
                lo, hi = aabb[axis]
                over = max(0.0, lo - float(p[i]), float(p[i]) - hi)
                if over > 0.08:
                    far_outside = True
                    break
        reachable = bool(ik_grasp.get("ok") and not far_outside)
        return {
            "reachable": reachable,
            "in_workspace_aabb": inside,
            "near_workspace_limit": bool(near_edge or not inside),
            "workspace_margin_m": margins,
            "xyz": [float(x) for x in p],
            "ik_grasp": ik_grasp,
            "ik_approach": ik_approach,
            "approach_ok": bool(ik_approach.get("ok")),
            "envelope": {k: list(v) for k, v in aabb.items()},
            "soft_aabb_miss": bool((not inside) and bool(ik_grasp.get("ok")) and not far_outside),
        }

    def _probe_ik(self, xyz: np.ndarray) -> dict[str, Any]:
        if not self.enable_ik:
            return {"ok": False, "reason": "ik_disabled"}
        try:
            kwargs: dict[str, Any] = {"gripper": 40.0}
            # Real arm: enforce top-down + residual; sim/mock ignore unknown kwargs.
            import inspect

            sig = inspect.signature(self.emb.solve_ik)
            if "prefer_topdown" in sig.parameters:
                kwargs["prefer_topdown"] = True
            if "max_error_m" in sig.parameters:
                kwargs["max_error_m"] = float(
                    self.robot_cfg.get("ik_error_warn_m") or 0.02
                )
            if "apply_step_limit" in sig.parameters:
                kwargs["apply_step_limit"] = False
            q = self.emb.solve_ik(np.asarray(xyz, dtype=float), **kwargs)
            out: dict[str, Any] = {"ok": True}
            if hasattr(q, "tolist"):
                out["q_deg"] = [round(float(x), 2) for x in list(q)[:6]]
            # Double-check residual when FK is available (catches silent bad IK).
            if hasattr(self.emb, "end_effector_xyz"):
                # solve_ik already validated on real; for sim, compare if possible
                pass
            return out
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            err = None
            if "error" in msg:
                # e.g. "unreachable (error 0.035 m)"
                import re

                m = re.search(r"error\s+([0-9.]+)\s*m", msg)
                if m:
                    err = float(m.group(1))
            return {"ok": False, "reason": msg, "ik_error_m": err}

    def _ensure_empty_close_baseline(self) -> None:
        """Measure the empty jaw stop once, while nothing is in the gripper."""
        if self.capabilities._empty_close_deg is not None:
            return
        if not hasattr(self.emb, "get_obs") or not hasattr(self.emb, "step"):
            return
        try:
            touching = list(self.emb.grasped_object_names() or []) if hasattr(self.emb, "grasped_object_names") else []
        except Exception:  # noqa: BLE001
            touching = []
        if touching or self.holding:
            return
        try:
            action = np.asarray(self.emb.get_obs()["agent_pos"], dtype=np.float32).reshape(-1).copy()
        except Exception:  # noqa: BLE001
            return
        if action.size < 6:
            return
        # Sim reset can leave the jaws already shut. Open them before measuring the empty stop.
        if float(action[5]) < 20.0:
            opened = action.copy()
            opened[5] = 40.0
            try:
                for _ in range(max(1, int(self.control_hz) // 2)):
                    self.emb.step(opened)
                action = np.asarray(self.emb.get_obs()["agent_pos"], dtype=np.float32).reshape(-1).copy()
            except Exception:  # noqa: BLE001
                return
            if action.size < 6 or float(action[5]) < 20.0:
                return
        closed = action.copy()
        closed[5] = 0.0
        samples: list[float] = []
        try:
            for _ in range(max(1, int(self.control_hz))):
                self.emb.step(closed)
                samples.append(float(self.emb.get_obs()["agent_pos"][5]))
            try:
                touched_after = list(self.emb.grasped_object_names() or [])
            except Exception:  # noqa: BLE001
                touched_after = []
            opened = action.copy()
            opened[5] = max(float(action[5]), 40.0)
            for _ in range(max(1, int(self.control_hz) // 2)):
                self.emb.step(opened)
        except Exception:  # noqa: BLE001
            return
        if touched_after or not samples:
            return
        self.capabilities.set_empty_close_baseline(samples[-8:])

    def _close_jaws_in_place(self, *, seconds: float = 3.0, grip: float = 0.0) -> float:
        """Close gripper in place and sample drive feedback for the grasp cue.

        The cue checks contact. It does not certify that the instruction succeeded.
        """
        steps = max(1, int(round(float(seconds) * self.control_hz)))
        stable_need = max(6, int(round(0.25 * self.control_hz)))
        closed_need = max(5, int(round(0.2 * self.control_hz)))
        stable = 0
        closed_stable = 0
        prev: float | None = None
        plateau: float | None = None
        for _tick in range(steps):
            obs = self.emb.get_obs()
            action = np.asarray(obs["agent_pos"], dtype=np.float32).copy()
            action[5] = float(grip)
            _, _, term, trunc, info = self.emb.step(action)
            self._track(info, term, trunc)
            self._sample_drive_close()
            try:
                g = float(self.emb.get_obs()["agent_pos"][5])
            except Exception:  # noqa: BLE001
                g = float(grip)
            if prev is not None and abs(g - prev) < 0.7:
                stable += 1
            else:
                stable = 0
            prev = g
            if plateau is None and stable >= stable_need and g >= 6.0:
                plateau = g
            if abs(g - float(grip)) <= 3.0 and stable >= 1:
                closed_stable += 1
            else:
                closed_stable = 0
            if closed_stable >= closed_need:
                break
            if plateau is not None and stable >= stable_need:
                break
            if term or trunc:
                break
        self._last_gripper_plateau_deg = float(plateau) if plateau is not None else None
        try:
            final = float(self.emb.get_obs()["agent_pos"][5])
        except Exception:  # noqa: BLE001
            final = float(grip)
        return final

    def _start_pick_track(self, query: str, seed: dict[str, Any] | None) -> LiveBoxTrack | None:
        if self.measure_backend == "privileged" or self.capabilities.detector is None:
            return None
        if not seed or seed.get("box_xywh") is None or seed.get("center_uv") is None:
            return None
        image = self.emb.camera_image("front")
        if image is None:
            return None
        every = float((self.perception_cfg.get("yolo_world") or {}).get("track_detect_every_s") or 0.45)
        return LiveBoxTrack(
            self.capabilities.detector,
            query,
            box_xywh=[float(v) for v in seed["box_xywh"]],
            center_uv=[float(v) for v in seed["center_uv"]],
            image=np.asarray(image),
            detect_every_s=every,
        )

    def _track_grasp_xy(
        self,
        track: LiveBoxTrack | None,
        grasp: np.ndarray,
        *,
        gate_m: float = 0.04,
    ) -> np.ndarray:
        if track is None:
            return grasp
        image = self.emb.camera_image("front")
        if image is None:
            return grasp
        snap = track.observe(image)
        if not snap.get("ok"):
            return grasp
        wh = (int(image.shape[1]), int(image.shape[0]))
        measured = self._plane_xyz_from_uv(snap["center_uv"], wh)
        if measured is None:
            return grasp
        jump = float(np.linalg.norm(measured[:2] - grasp[:2]))
        # A far re-detection is usually another instance. Keep the pose already
        # approached instead of aborting a pick that is still on the object.
        if jump > gate_m:
            return grasp
        updated = grasp.copy()
        updated[0] = float(measured[0])
        updated[1] = float(measured[1])
        return updated

    def _require_ee_near(self, xyz: np.ndarray, *, tol_m: float, label: str) -> None:
        """Raise approach_short/unreachable if FK TCP is not near the waypoint.

        Desk picks care about XY on the table: a mostly-vertical residual can
        still leave jaws short of the object in the cameras.
        """
        if not hasattr(self.emb, "end_effector_xyz"):
            return
        try:
            ee = self.emb.end_effector_xyz()
        except Exception:  # noqa: BLE001
            return
        if ee is None:
            return
        target = np.asarray(xyz, dtype=float).reshape(3)
        cur = np.asarray(ee, dtype=float).reshape(3)
        err = float(np.linalg.norm(cur - target))
        err_xy = float(np.linalg.norm(cur[:2] - target[:2]))
        if err <= float(tol_m) and err_xy <= max(0.012, float(tol_m) * 0.75):
            return
        tag = "approach_short" if err <= 0.08 else "unreachable"
        raise RuntimeError(
            f"IK target {np.round(target, 3).tolist()} is {tag} "
            f"(error {err:.3f} m xy={err_xy:.3f} m at {label})"
        )

    def _ee_within(self, xyz: np.ndarray, tol_m: float) -> bool:
        if not hasattr(self.emb, "end_effector_xyz"):
            return False
        try:
            ee = self.emb.end_effector_xyz()
        except Exception:
            return False
        if ee is None:
            return False
        err = float(np.linalg.norm(np.asarray(ee, dtype=float).reshape(3) - np.asarray(xyz, dtype=float).reshape(3)))
        return err <= float(tol_m)

    def _execute_tracked_motions(
        self,
        motions: list[tuple[np.ndarray, float, float]],
        track: LiveBoxTrack | None,
        grasp: np.ndarray,
    ) -> np.ndarray:
        """Approach while the live box may shift the grasp within a small gate."""
        if track is None:
            self._execute_motions(motions)
            return grasp
        tol = float(self.robot_cfg.get("ik_goto_tol_m") or 0.02)
        anchor = grasp[:2].copy()
        for position, grip, seconds in motions:
            target = np.asarray(position, dtype=float).reshape(3).copy()
            target[0] += float(grasp[0] - anchor[0])
            target[1] += float(grasp[1] - anchor[1])
            steps = max(1, int(round(float(seconds) * self.control_hz)))
            goal = None
            for i in range(steps):
                if i % 4 == 0 or goal is None:
                    before = grasp[:2].copy()
                    grasp = self._track_grasp_xy(track, grasp)
                    delta = grasp[:2] - before
                    target[0] += float(delta[0])
                    target[1] += float(delta[1])
                    try:
                        goal = self.emb.solve_ik(target, gripper=grip)
                    except TypeError:
                        goal = self.emb.solve_ik(target, gripper=grip)
                    except RuntimeError:
                        if goal is None:
                            raise
                current = np.asarray(self.emb.get_obs()["agent_pos"], dtype=np.float32)
                goal_arr = np.asarray(goal, dtype=np.float32)
                # One control tick toward the latest IK goal. The adapter still applies its own step limit.
                action = current + np.clip(goal_arr - current, -8.0, 8.0)
                action[5] = grip
                _, _, term, trunc, info = self.emb.step(action.astype(np.float32))
                self._track(info, term, trunc)
                if term or trunc:
                    return grasp
                if self._ee_within(target, tol):
                    break
                if self.terminated or self.truncated:
                    return grasp
        return grasp

    def _execute_motions(self, motions: list[tuple[np.ndarray, float, float]]) -> None:
        """Follow Cartesian waypoints. Prefer embodiment.goto_cartesian (re-solve IK)."""
        use_goto = callable(getattr(self.emb, "goto_cartesian", None))
        start = np.asarray(self.emb.get_obs()["agent_pos"], dtype=np.float32)
        tol = float(self.robot_cfg.get("ik_goto_tol_m") or 0.02)
        for position, grip, seconds in motions:
            xyz = np.asarray(position, dtype=float).reshape(3)
            if use_goto:
                try:
                    self.emb.goto_cartesian(
                        xyz,
                        gripper=float(grip),
                        seconds=float(seconds),
                        prefer_topdown=True,
                        tol_m=tol,
                    )
                except Exception:
                    # Surface as unreachable for pick/place gates.
                    raise
                info = getattr(self.emb, "last_info", None) or {}
                self._track(info if isinstance(info, dict) else {}, False, False)
                if self.terminated or self.truncated:
                    return
                start = np.asarray(self.emb.get_obs()["agent_pos"], dtype=np.float32)
                continue
            # Fallback (sim/mock): single IK solve + blend, and stop once the tip arrives.
            try:
                goal = self.emb.solve_ik(xyz, gripper=grip)
            except TypeError:
                goal = self.emb.solve_ik(xyz, gripper=grip)
            steps = max(1, int(round(seconds * self.control_hz)))
            for i in range(1, steps + 1):
                t = i / steps
                blend = t * t * (3 - 2 * t)
                action = start + blend * (goal - start)
                action[5] = grip
                _, _, term, trunc, info = self.emb.step(action.astype(np.float32))
                self._track(info, term, trunc)
                if term or trunc:
                    return
                if i > 2 and self._ee_within(xyz, tol):
                    break
            start = np.asarray(self.emb.get_obs()["agent_pos"], dtype=np.float32)

    def _track(self, info: dict[str, Any], term: bool, trunc: bool) -> None:
        self.last_info = info or {}
        if info.get("is_success"):
            # Scoreboard only — never ends the agent loop / never sets agent belief.
            self.success = True
        # Ignore env terminate-on-success; timeouts (trunc) and hard failures still stop.
        if term and not info.get("is_success"):
            self.terminated = True
        if trunc:
            self.truncated = True

    def _safe_info_for_agent(self) -> dict[str, Any]:
        if self.measure_backend == "privileged":
            info = self.last_info or {}
            return {
                "is_success": bool(info.get("is_success", self.success)),
                "failure_reason": info.get("failure_reason"),
            }
        return {"holding": self.holding}

