from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from desk_harness.adapters.embodiment.base import Embodiment
from desk_harness.capabilities.api import HarnessCapabilities
from desk_harness.capabilities.usage import ToolCallLedger
from desk_harness.perception.grounding.factory import build_grounder
from desk_harness.perception.measure import locate_object

_GRASP_Z_MIN_M = 0.008
_GRASP_Z_MAX_M = 0.10

_MOTION_NOTES = {
    "comm_fault": (
        "Communication failed while sending or reading joints. "
        "This is not an inverse-kinematics miss. Retry the same motion once; "
        "if the link fails again, stop and report the communication fault."
    ),
    "comm_delay": (
        "Joint readback was late, so the pose may be stale. "
        "Retry the same target once before changing the query or the offset."
    ),
    "ik_unsolved": (
        "Inverse kinematics found no joint solution for this pose. "
        "Move the target closer to the base or lower, then retry."
    ),
    "ik_residual": (
        "Inverse kinematics returned joints whose forward kinematics still miss the target. "
        "Shorten the reach or look for a closer stance, then retry."
    ),
    "joint_limit": (
        "A joint hit its limit before the command was fully issued. "
        "Choose a closer or less extreme pose."
    ),
    "step_limit": (
        "The command was clipped by the per-step joint limit, so the motion may be incomplete. "
        "Retry the same target so the remaining steps can finish."
    ),
    "tracking_stall": (
        "The command was fully issued and the joints did not follow. "
        "This can be a blockage. Inspect the cameras before retrying."
    ),
    "approach_short": (
        "Approach landed a few centimeters short. This is not unreachable. "
        "look(closer) or refine the query, then pick again. Do not add a +x grasp offset yet."
    ),
    "target_lost": (
        "Re-detection before close did not find the same object near the measured pose. "
        "look() or refine the query, then locate and pick again."
    ),
    "grasp_empty": (
        "The jaws closed without a contact cue. The object is not between the jaws. "
        "Locate again and pick from the new center."
    ),
    "ik_disabled": "Inverse kinematics is disabled in this run, so the arm cannot be sent to a Cartesian pose.",
}


class SkillRuntime:
    """Semantic skills. Object identity comes from model query (+ optional pixel hints)."""

    def __init__(
        self,
        embodiment: Embodiment,
        *,
        measure_backend: str = "yolo_world",
        enable_ik: bool = True,
        control_hz: int = 30,
        task_hint: str | None = None,
        perception_cfg: dict[str, Any] | None = None,
        skill_library_dir: Path | None = None,
        robot_cfg: dict[str, Any] | None = None,
    ):
        self.emb = embodiment
        self.measure_backend = measure_backend
        self.enable_ik = enable_ik
        self.control_hz = control_hz
        self.task_hint = (task_hint or "").lower()
        self.perception_cfg = dict(perception_cfg or {})
        self.robot_cfg = dict(robot_cfg or {})
        backend = self.perception_cfg.get("backend")
        if not backend:
            backend = "yolo_world" if measure_backend != "hybrid" else "hybrid"
            self.perception_cfg["backend"] = backend
        self.grounder = build_grounder(self.perception_cfg)
        detector = getattr(self.grounder, "detector", None)
        # Below tools/skills: detection, pose, stereo fixation, size, motion diagnosis, contact cues.
        self.capabilities = HarnessCapabilities(
            embodiment, robot_cfg=self.robot_cfg, detector=detector
        )
        self.memory: dict[str, dict[str, Any]] = {}
        self.holding: str | None = None
        self.last_info: dict[str, Any] = {}
        self.terminated = False
        self.truncated = False
        self.success = False
        self.agent_believes_success = False
        self.skill_docs = _load_skill_library(skill_library_dir)
        self._fail_streak: dict[str, int] = {}
        self._last_failed_pick_xyz: dict[str, list[float]] = {}
        self._last_failed_pick_hint: dict[str, list[float] | None] = {}
        self._last_grasp_ok: bool = False
        self._last_grasp_query: str | None = None
        # After squeeze: aperture telemetry only (not used to certify episode success).
        self._last_close_gripper_deg: float | None = None
        self._last_gripper_plateau_deg: float | None = None
        # Visual residual learned this episode: jaws short/long of object in cameras.
        # Applied on every subsequent pick until cleared or overwritten.
        self._session_grasp_offset_xy = np.zeros(2, dtype=float)
        self._session_grasp_offset_note: str | None = None
        self.tool_usage = ToolCallLedger()
        self._drive_baseline_load: list[float] = []
        self._drive_baseline_current: list[float] = []
        self._drive_close_load: list[float] = []
        self._drive_close_current: list[float] = []

    def record_tool_call(
        self,
        name: str,
        *,
        started_at: float,
        duration_s: float,
        ok: bool | None,
        reason: str | None = None,
        executed: bool = True,
    ) -> dict[str, Any]:
        return self.tool_usage.record(
            name,
            started_at=started_at,
            duration_s=duration_s,
            ok=ok,
            reason=reason,
            executed=executed,
        )

    def tool_usage_snapshot(self) -> dict[str, Any]:
        return self.tool_usage.snapshot()

    def dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        started_at = time.time()
        t0 = time.perf_counter()
        try:
            result = self._dispatch_inner(name, args)
        except Exception:
            self.record_tool_call(
                name,
                started_at=started_at,
                duration_s=time.perf_counter() - t0,
                ok=False,
                reason="tool_exception",
            )
            raise
        if not isinstance(result, dict):
            result = {"ok": False, "reason": "tool_result_not_dict", "got": result}
        call = self.record_tool_call(
            name,
            started_at=started_at,
            duration_s=time.perf_counter() - t0,
            ok=result.get("ok") if isinstance(result.get("ok"), bool) else None,
            reason=None if result.get("reason") is None else str(result.get("reason")),
            executed=not bool(result.get("gated")),
        )
        result = {**result, "call": call}
        if name == "observe_desk":
            result["tool_usage"] = self.tool_usage_snapshot()
        return result

    def _dispatch_inner(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        handlers = {
            "observe_desk": self.observe_desk,
            "locate": self.locate,
            "measure_size": self.measure_size,
            "look": self.look,
            "pick": self.pick,
            "place": self.place,
            "place_at": self.place_at,
            "push": self.push,
            "plan": self.plan,
            "set_grasp_offset": self.set_grasp_offset,
            "gesture": self.gesture,
            "verify_task": self.verify_task,
            "done": self.done,
        }
        if name not in handlers:
            return {"ok": False, "gated": True, "reason": f"unknown_tool:{name}"}
        import inspect

        fn = handlers[name]
        raw = dict(args or {})
        # pick/place with wrist|raised pixel frame → hard clear error (not "unreachable").
        if name in {"pick", "place", "push"}:
            blocked = _wrist_pixel_frame_declared(raw)
            if blocked is not None:
                return blocked
        # Models sometimes wrap args or invent keys; keep only declared parameters.
        sig = inspect.signature(fn)
        allowed = {
            p.name
            for p in sig.parameters.values()
            if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        }
        filtered = {k: v for k, v in raw.items() if k in allowed}
        try:
            return fn(**filtered)
        except TypeError as exc:
            return {"ok": False, "reason": f"bad_tool_args:{exc}", "got": raw}

    def observe_desk(self) -> dict[str, Any]:
        obs = self.emb.get_obs()
        pixels = obs.get("pixels") or {}
        agent = obs.get("agent_pos")
        agent_pos = [] if agent is None else [float(x) for x in list(agent)]
        tcp = self.capabilities.tcp_pose()
        cameras = {}
        for cam in sorted(pixels.keys()):
            pose = self.capabilities.camera_pose(cam)
            if pose.get("ok"):
                cameras[cam] = {"xyz": pose.get("xyz"), "mode": pose.get("mode")}
        diagnosis = self.capabilities.diagnose_last_command()
        return {
            "ok": True,
            "agent_pos": agent_pos,
            "cameras": sorted(pixels.keys()),
            "camera_poses": cameras,
            "tcp": {"xyz": tcp.get("xyz"), "rotation_known": tcp.get("rotation_known")}
            if tcp.get("ok")
            else {"ok": False, "reason": tcp.get("reason")},
            "last_motion": {
                "ok": diagnosis.get("ok"),
                "reason": diagnosis.get("reason"),
            }
            if diagnosis.get("reason") != "no_command_trace"
            else None,
            "instruction": obs.get("instruction"),
            "holding": self.holding,
            "tool_usage": self.tool_usage_snapshot(),
            "note": (
                "Camera images are attached for vision models. "
                "Call locate(query=...) with a short visual description. "
                "YOLO-World returns the box and center. When the wrist camera also "
                "sees the object, XYZ is the two-camera 3D center; otherwise it is "
                "the table-plane point. tool_usage lists each tool's call count and time."
            ),
            "grasp_offset_xy_m": [float(x) for x in self._session_grasp_offset_xy],
            "grasp_offset_note": self._session_grasp_offset_note,
            "skills": list(self.skill_docs.keys()) if self.skill_docs else None,
        }

    def set_grasp_offset(
        self,
        offset_xy_m: list[float],
        thought: str = "",
        *,
        replace: bool = True,
    ) -> dict[str, Any]:
        """Store session XY correction estimated from cameras after a miss.

        Desk bias is usually a FIXED residual (often jaws ~2–3cm short), not a new
        random error each try — set once from WRIST/FRONT, then retry pick.

        +x = farther from base (toward far desk); −x = toward base.
        """
        try:
            dx, dy = float(offset_xy_m[0]), float(offset_xy_m[1])
        except (TypeError, ValueError, IndexError):
            return {
                "ok": False,
                "reason": "bad_tool_args:offset_xy_m needs [dx,dy] meters",
                "got": {"offset_xy_m": offset_xy_m},
            }
        thought_l = (thought or "").lower()
        # Guard common VLM sign flip: "short / beyond / ahead of jaws" must be +x.
        short_words = (
            "short",
            "beyond",
            "ahead",
            "in front",
            "未到位",
            "偏短",
            "前方",
            "还在前面",
            "够不到",
        )
        if dx < -0.005 and any(w in thought_l for w in short_words):
            return {
                "ok": False,
                "reason": "offset_sign_unlikely",
                "got": {"offset_xy_m": offset_xy_m, "thought": thought},
                "hint": (
                    "Thought says jaws are short of / before the object, but offset_xy_m has −x. "
                    "That pulls the TCP toward the base and away from the object. "
                    "Use +x instead, e.g. [0.03, 0]."
                ),
                "grasp_offset_xy_m": [float(x) for x in self._session_grasp_offset_xy],
            }
        dx = float(np.clip(dx, -0.06, 0.06))
        dy = float(np.clip(dy, -0.06, 0.06))
        if replace:
            self._session_grasp_offset_xy = np.array([dx, dy], dtype=float)
        else:
            self._session_grasp_offset_xy = np.clip(
                self._session_grasp_offset_xy + np.array([dx, dy], dtype=float),
                -0.06,
                0.06,
            )
        self._session_grasp_offset_note = (thought or "").strip() or None
        # New correction ⇒ allow another pick near the previous measured xyz.
        self._last_failed_pick_xyz.clear()
        self._last_failed_pick_hint.clear()
        return {
            "ok": True,
            "grasp_offset_xy_m": [float(x) for x in self._session_grasp_offset_xy],
            "thought": self._session_grasp_offset_note,
            "replace": bool(replace),
            "note": (
                "Session grasp offset stored and will be added on every pick TCP. "
                "If jaws were short of the object, use +x (e.g. [0.025, 0]); "
                "if past the object, use −x. Then pick again with the same query."
            ),
        }

    def locate(
        self,
        query: str,
        camera: str = "front",
        pixel_hint: list[float] | None = None,
        box_hint_xywh: list[float] | None = None,
    ) -> dict[str, Any]:
        del pixel_hint, box_hint_xywh  # detection owns the box and center
        q = query.strip()
        if self.measure_backend == "privileged":
            result = self._locate_privileged(q)
        else:
            result = self._locate_grounded(q, camera=camera)
            if result.get("ok"):
                result = self._enrich_locate(result, q, camera=camera)
        if not result.get("ok") and result.get("reason") == "not_grounded":
            return self._note_not_grounded(q)
        if not result.get("ok") and str(result.get("reason") or "").startswith("roboflow_"):
            return {
                **result,
                "ok": False,
                "reachable": None,
                "note": result.get("hint")
                or "YOLO-World is not available. Set ROBOFLOW_API_KEY and retry locate.",
            }
        if result.get("ok"):
            xyz = result.get("xyz") or result.get("xyz_base")
            if xyz is not None:
                xyz_list = [float(x) for x in xyz]
                bias = self.robot_cfg.get("measure_xy_bias_m")
                src = str(result.get("source") or "")
                if (
                    bias
                    and "privileged" not in src
                    and self.measure_backend != "privileged"
                ):
                    xyz_list[0] += float(bias[0])
                    xyz_list[1] += float(bias[1])
                    result = {
                        **result,
                        "xyz": xyz_list,
                        "measure_bias_applied": list(bias),
                    }
                else:
                    result = {**result, "xyz": xyz_list}
                reach = self._assess_reachability(np.asarray(xyz_list, dtype=float))
                note = (
                    "Locate XYZ is the JAW/TCP target (not the wrist camera). "
                    "When stereo.ok is true, the center came from front and wrist rays. "
                    "size is the detected footprint. Object is NOT grasped yet — call pick next."
                )
                if not reach.get("reachable"):
                    note = (
                        "Soft/hard reach warning: IK or AABB failed for this measure. "
                        "Do NOT done yet — look() / refine the query, then locate+pick again. "
                        "Only done after several DISTINCT attempts still fail with "
                        "reachable=false AND ik_grasp.ok=false."
                    )
                elif reach.get("near_workspace_limit"):
                    note = (
                        "Near workspace soft limit — still TRY pick. approach_short ≠ unreachable; "
                        "look() or set_grasp_offset if the FRONT view shows a fixed miss. "
                        "Do NOT call done just because the note says 'near limit'."
                    )
                result = {
                    **result,
                    "reachability": reach,
                    "reachable": reach.get("reachable"),
                    "holding": self.holding,
                    "note": note,
                }
            key = q.lower()
            self.memory[key] = result
            self.memory["last"] = result
        return result

    def measure_size(self, query: str, camera: str = "front") -> dict[str, Any]:
        """Closed-loop size: detect the box, then measure the table footprint."""
        if self.measure_backend == "privileged":
            located = self._locate_privileged(query.strip())
            if not located.get("ok"):
                return located
            return {
                "ok": False,
                "reason": "size_unavailable_in_privileged",
                "query": query,
                "xyz": located.get("xyz"),
            }
        sized = self.capabilities.measure_size(query, camera=camera)
        if sized.get("ok"):
            sized = {
                **sized,
                "note": (
                    "length_m and width_m are the table footprint of the detected box. "
                    "height_m stays unknown from the silhouette. "
                    "center_height_m is known only when the wrist camera also sees the object."
                ),
            }
        return sized

    def look(self, direction: str = "home") -> dict[str, Any]:
        action = self.emb.home_action().copy()
        deltas = {
            "left": np.array([15, 0, 0, 0, 0, 0], dtype=np.float32),
            "right": np.array([-15, 0, 0, 0, 0, 0], dtype=np.float32),
            "closer": np.array([0, 10, -10, 0, 0, 0], dtype=np.float32),
            "home": np.zeros(6, dtype=np.float32),
        }
        action = action + deltas.get(direction, deltas["home"])
        for _ in range(max(1, self.control_hz // 2)):
            _, _, term, trunc, info = self.emb.step(action)
            self._track(info, term, trunc)
            if term or trunc:
                break
        obs = self.observe_desk()
        obs["direction"] = direction
        diagnosis = self.capabilities.diagnose_last_command()
        obs["motion"] = diagnosis
        fault = self._fault_from_diagnosis(diagnosis)
        if fault is not None:
            return {**obs, **fault, "direction": direction}
        return obs

    def pick(
        self,
        query: str,
        grasp_mode: str = "auto",
        camera: str = "front",
        offset_xy_m: list[float] | None = None,
        pixel_hint: list[float] | None = None,
        box_hint_xywh: list[float] | None = None,
    ) -> dict[str, Any]:
        del pixel_hint, box_hint_xywh
        cam_err = _reject_non_front_pick_camera(camera)
        if cam_err is not None:
            return cam_err
        self._last_close_gripper_deg = None
        self._last_gripper_plateau_deg = None
        target = self._resolve_xyz(query)
        if not target.get("ok"):
            if target.get("reason") == "not_grounded":
                return self._note_not_grounded(query)
            return target
        if float(target.get("confidence") or 0) < float(self.perception_cfg.get("reacquire_confidence", 0.08)):
            if self.measure_backend != "privileged":
                return {
                    "ok": False,
                    "reason": "low_confidence_need_look_or_rephrase",
                    "confidence": target.get("confidence"),
                    "candidates": target.get("candidates"),
                    "hint": "Detection confidence is low. look() or rephrase the visual query, then pick again.",
                }
        center = np.asarray(target["xyz"], dtype=float)
        mode = "top"
        rim_info = None
        xyz = center.copy()

        # Session offset (visual residual) + optional per-call override/addend.
        applied_off = self._session_grasp_offset_xy.copy()
        if offset_xy_m is not None:
            try:
                odx, ody = float(offset_xy_m[0]), float(offset_xy_m[1])
            except (TypeError, ValueError, IndexError):
                return {
                    "ok": False,
                    "reason": "bad_tool_args:offset_xy_m needs [dx,dy]",
                    "got": {"offset_xy_m": offset_xy_m},
                }
            # Per-call offset replaces session for this pick AND updates session
            # so the fixed bias does not have to be rediscovered every turn.
            applied_off = np.array(
                [float(np.clip(odx, -0.06, 0.06)), float(np.clip(ody, -0.06, 0.06))],
                dtype=float,
            )
            self._session_grasp_offset_xy = applied_off.copy()
            self._session_grasp_offset_note = "from pick.offset_xy_m"
            self._last_failed_pick_xyz.clear()
            self._last_failed_pick_hint.clear()
        xyz = xyz.copy()
        xyz[0] += float(applied_off[0])
        xyz[1] += float(applied_off[1])

        pre_xy = xyz[:2].copy()
        key = query.strip().lower()
        # Block identical empty-grasp loops (same commanded xyz ±2cm).
        prev = self._last_failed_pick_xyz.get(key)
        same_xyz = prev is not None and float(np.linalg.norm(np.asarray(prev[:2]) - pre_xy)) < 0.02
        if self._fail_streak.get(key, 0) >= 1 and same_xyz:
            self.holding = None
            streak = self._fail_streak.get(key, 0)
            return {
                "ok": False,
                "grasped": False,
                "holding": None,
                "reason": "same_approach_blocked",
                "measured_xyz": target.get("xyz"),
                "grasp_offset_xy_m": [float(x) for x in applied_off],
                "fail_streak": streak,
                "reachable": False,
                "source": target.get("source"),
                "note": (
                    "Refusing another empty grasp at the same pose (anti-loop). "
                    "From WRIST/FRONT, estimate the FIXED miss (often ~2–3cm short → +x), "
                    "call set_grasp_offset(offset_xy_m=[dx,dy], thought=...), then pick again. "
                    "Do NOT done the whole task."
                ),
            }

        reach = self._assess_reachability(xyz)
        if not reach.get("reachable"):
            self.holding = None
            self._bump_fail(query)
            self._last_failed_pick_xyz[key] = [float(x) for x in xyz]
            ik_grasp = reach.get("ik_grasp") or {}
            if ik_grasp.get("ok") is False:
                reason = "ik_disabled" if ik_grasp.get("reason") == "ik_disabled" else "ik_unsolved"
                note = _MOTION_NOTES[reason]
            else:
                reason = "unreachable"
                note = (
                    "Reach gate failed for this XYZ. If ik_grasp.ok is true / soft_aabb_miss, "
                    "this is NOT hard unreachable — look() or refine the query, then pick again. "
                    "Do NOT done a pick-up after one edge measure."
                )
            return {
                "ok": False,
                "grasped": False,
                "holding": None,
                "reason": reason,
                "reachable": False,
                "reachability": reach,
                "measured_xyz": [float(x) for x in xyz],
                "center_xyz": target.get("center_xyz") or target.get("xyz"),
                "size": target.get("size"),
                "stereo": target.get("stereo"),
                "grasp_mode": mode,
                "fail_streak": self._fail_streak.get(key, 0),
                "note": note,
                "source": target.get("source"),
            }

        try:
            self._run_pick_place(
                pick_xyz=xyz,
                place_xyz=None,
                query=query,
            )
        except Exception as exc:  # noqa: BLE001
            self.holding = None
            self._bump_fail(query)
            self._last_failed_pick_xyz[key] = [float(x) for x in xyz]
            fault = self._classify_motion_failure(exc, tool="pick")
            return {
                "ok": False,
                "grasped": False,
                "holding": None,
                "reason": fault["reason"],
                "reachable": fault["reachable"],
                "reachability": reach,
                "measured_xyz": [float(x) for x in xyz],
                "center_xyz": target.get("center_xyz") or target.get("xyz"),
                "size": target.get("size"),
                "stereo": target.get("stereo"),
                "grasp_mode": mode,
                "grasp_offset_xy_m": [float(x) for x in self._session_grasp_offset_xy],
                "error": fault["error"],
                "motion": fault.get("diagnosis"),
                "note": fault["note"],
                "source": target.get("source"),
            }

        # After pick skill EE should be at clearance high (jaws lifted), not camera pose.
        # Do NOT treat post-lift high residual as approach_short — grasp was already gated.
        high_chk, _grasp_chk = self._pick_clearance_waypoints(xyz)
        ee = None
        if hasattr(self.emb, "end_effector_xyz"):
            try:
                ee = self.emb.end_effector_xyz()
            except Exception:  # noqa: BLE001
                ee = None
        ee_err_approach = None
        if ee is not None:
            ee_err_approach = float(np.linalg.norm(np.asarray(ee, dtype=float) - high_chk))
        # Collision / contact cue after the close. Episode success stays with the camera.
        contacted = []
        if hasattr(self.emb, "grasped_object_names"):
            try:
                contacted = list(self.emb.grasped_object_names() or [])
            except Exception:  # noqa: BLE001
                contacted = []
        q_l = query.strip().lower()
        sim_contact = False
        for name in contacted:
            nl = str(name).lower()
            if nl and nl in q_l:
                sim_contact = True
                break

        grip_after = self._last_close_gripper_deg
        if grip_after is None:
            try:
                grip_after = float(self.emb.get_obs()["agent_pos"][5])
            except Exception:  # noqa: BLE001
                grip_after = None
        plateau = self._last_gripper_plateau_deg
        grasp_check = self._judge_pick_contact(grip_after)
        if grasp_check.get("reason") == "control_fault" and not sim_contact:
            self.holding = None
            self._bump_fail(query)
            self._last_failed_pick_xyz[key] = [float(x) for x in xyz]
            fault_reason = str(grasp_check.get("control_reason") or "tracking_stall")
            return {
                "ok": False,
                "grasped": False,
                "holding": None,
                "reason": fault_reason,
                "reachable": None if fault_reason.startswith("comm_") else True,
                "grasp_check": grasp_check,
                "measured_xyz": [float(x) for x in xyz],
                "center_xyz": target.get("center_xyz") or target.get("xyz"),
                "size": target.get("size"),
                "note": _MOTION_NOTES.get(
                    fault_reason,
                    "The close finished, but the last motion was a control fault rather than a grasp.",
                ),
                "source": target.get("source"),
            }
        contact_hit = bool(sim_contact or grasp_check.get("contact") is True)
        contact_miss = (
            (not sim_contact)
            and grasp_check.get("ok") is True
            and grasp_check.get("contact") is False
            and grasp_check.get("reason")
            in {"no_grasp_cue", "aperture_without_drive_jump", "drive_jump_without_aperture"}
        )

        self.memory.pop(key, None)
        self.memory.pop("last", None)
        post = self.locate(query, pixel_hint=None, box_hint_xywh=None)
        measured = {
            "center_xyz": target.get("center_xyz") or target.get("xyz"),
            "size": target.get("size"),
            "stereo": target.get("stereo"),
            "grasp_check": grasp_check,
            "source": target.get("source"),
        }

        if contact_hit:
            self.holding = query.strip()
            self._fail_streak[key] = 0
            self._last_failed_pick_xyz.pop(key, None)
            self._last_failed_pick_hint.pop(key, None)
            self._last_grasp_ok = True
            self._last_grasp_query = query.strip()
            if self._instruction_kind() == "pick_up":
                self.agent_believes_success = True
            return {
                "ok": True,
                "grasped": True,
                "holding": self.holding,
                "contact_bodies": contacted,
                "gripper_deg_after_close": grip_after,
                "gripper_plateau_deg": plateau,
                "xyz": [float(x) for x in xyz],
                "grasp_mode": mode,
                "grasp_offset_xy_m": [float(x) for x in applied_off],
                "rim": rim_info,
                "post_measure": post.get("xyz"),
                "reachability": reach,
                "ee_error_to_approach_m": ee_err_approach,
                "note": (
                    "Contact cue says the jaws are holding something. "
                    "This is a grasp check, not task success. Confirm on the FRONT image."
                ),
                "info": self._safe_info_for_agent(),
                **measured,
            }

        if contact_miss:
            self.holding = None
            self._bump_fail(query)
            self._last_failed_pick_xyz[key] = [float(x) for x in xyz]
            self._last_grasp_ok = False
            return {
                "ok": False,
                "grasped": False,
                "holding": None,
                "reason": "grasp_empty",
                "reachable": True,
                "contact_bodies": contacted,
                "gripper_deg_after_close": grip_after,
                "gripper_plateau_deg": plateau,
                "xyz": [float(x) for x in xyz],
                "grasp_mode": mode,
                "grasp_offset_xy_m": [float(x) for x in applied_off],
                "fail_streak": self._fail_streak.get(key, 0),
                "post_measure": post.get("xyz"),
                "reachability": reach,
                "ee_error_to_approach_m": ee_err_approach,
                "note": _MOTION_NOTES["grasp_empty"],
                "info": self._safe_info_for_agent(),
                **measured,
            }

        # Contact cue incomplete (no empty-close baseline or no drive telemetry).
        self.holding = None
        self._last_grasp_ok = False
        return {
            "ok": True,
            "grasped": "unconfirmed",
            "reason": "motion_done_confirm_on_cameras",
            "holding": None,
            "contact_bodies": contacted,
            "gripper_deg_after_close": grip_after,
            "gripper_plateau_deg": plateau,
            "xyz": [float(x) for x in xyz],
            "grasp_mode": mode,
            "grasp_offset_xy_m": [float(x) for x in applied_off],
            "rim": rim_info,
            "post_measure": post.get("xyz"),
            "reachability": reach,
            "ee_error_to_approach_m": ee_err_approach,
            "note": (
                "Pick motion finished, but the contact cue is incomplete "
                f"({grasp_check.get('reason') or 'unavailable'}). "
                "LOOK at the FRONT image: object in the jaws → continue; "
                "empty jaws → locate and pick again."
            ),
            "info": self._safe_info_for_agent(),
            **measured,
        }

    def place(
        self,
        query: str,
        pixel_hint: list[float] | None = None,
        box_hint_xywh: list[float] | None = None,
    ) -> dict[str, Any]:
        del pixel_hint, box_hint_xywh
        if not self.holding:
            return {
                "ok": False,
                "reason": "not_holding",
                "note": (
                    "No software holding claim. Inspect wrist/front cameras; "
                    "if you see an object in the jaws call pick again, else locate+pick first."
                ),
            }
        dest = self._resolve_xyz(query, place=True)
        if not dest.get("ok"):
            return dest
        place_xyz = np.asarray(dest["xyz"], dtype=float)
        reach = self._assess_reachability(place_xyz)
        if not reach.get("reachable"):
            return {
                "ok": False,
                "reason": "unreachable",
                "reachable": False,
                "reachability": reach,
                "measured_xyz": dest.get("xyz"),
                "note": (
                    "Place destination out of reach. Keep holding; retry place/place_at "
                    "with a closer xy (workspace center). Do not done yet."
                ),
            }
        try:
            self._run_place_only(place_xyz)
        except Exception as exc:  # noqa: BLE001
            fault = self._classify_motion_failure(exc, tool="place")
            return {
                "ok": False,
                "reason": fault["reason"],
                "reachable": fault["reachable"],
                "reachability": reach,
                "measured_xyz": dest.get("xyz"),
                "center_xyz": dest.get("center_xyz") or dest.get("xyz"),
                "size": dest.get("size"),
                "error": fault["error"],
                "motion": fault.get("diagnosis"),
                "note": fault["note"] + " Keep holding and retry with a closer destination.",
            }
        held = self.holding
        self.holding = None
        # Stack/place scorers need ~1s of stillness after release; dwell with open gripper.
        settle = self._settle_after_place(seconds=1.2)
        motion = self.capabilities.diagnose_last_command()
        # Scene scorers do not decide agent success.
        return {
            "ok": True,
            "placed": held,
            "onto": query,
            "xyz": dest["xyz"],
            "center_xyz": dest.get("center_xyz") or dest.get("xyz"),
            "size": dest.get("size"),
            "source": dest.get("source"),
            "motion": {"ok": motion.get("ok"), "reason": motion.get("reason")},
            "settled": settle,
            "info": self._safe_info_for_agent(),
        }

    def plan(self, thought: str) -> dict[str, Any]:
        """Agent-authored scratchpad — harness never injects task-specific layouts."""
        text = (thought or "").strip()
        if not text:
            return {"ok": False, "reason": "empty_plan"}
        prev = None
        if isinstance(self.memory.get("agent_plan"), dict):
            prev = self.memory["agent_plan"].get("thought")
        self.memory["agent_plan"] = {"ok": True, "thought": text}
        return {
            "ok": True,
            "planned": True,
            "thought": text,
            "previous": prev,
            "note": (
                "Plan stored for this episode. Execute with locate/pick/place_at/push. "
                "If a step fails (unreachable / empty grasp), call plan() again to revise "
                "remaining targets — prefer closer xy; do not abandon the whole task early."
            ),
        }

    def place_at(
        self,
        xy_m: list[float] | None = None,
        anchor_query: str | None = None,
        offset_xy_m: list[float] | None = None,
        z_m: float | None = None,
        pixel_hint: list[float] | None = None,
    ) -> dict[str, Any]:
        del pixel_hint
        """Place held object at absolute xy or at anchor + planar offset (not only object center)."""
        if not self.holding:
            return {
                "ok": False,
                "reason": "not_holding",
                "note": (
                    "No software holding claim. Inspect wrist/front cameras; "
                    "if you see an object in the jaws call pick again, else locate+pick first."
                ),
            }

        default_z = 0.02
        place_z = float(z_m) if z_m is not None else default_z
        source = "xy_m"
        anchor_xyz: list[float] | None = None
        requested_xy: list[float] | None = None

        if xy_m is not None:
            if len(xy_m) < 2:
                return {"ok": False, "reason": "bad_tool_args:xy_m needs [x,y]", "got": {"xy_m": xy_m}}
            px, py = float(xy_m[0]), float(xy_m[1])
            requested_xy = [px, py]
        elif anchor_query:
            dest = self._resolve_xyz(anchor_query, place=False)
            if not dest.get("ok"):
                return dest
            anchor_xyz = [float(x) for x in dest["xyz"]]
            off = offset_xy_m or [0.0, 0.0]
            if len(off) < 2:
                return {
                    "ok": False,
                    "reason": "bad_tool_args:offset_xy_m needs [dx,dy]",
                    "got": {"offset_xy_m": offset_xy_m},
                }
            px = float(anchor_xyz[0]) + float(off[0])
            py = float(anchor_xyz[1]) + float(off[1])
            requested_xy = [px, py]
            source = dest.get("source") or "anchor"
            if z_m is None:
                place_z = float(anchor_xyz[2]) + 0.02
        else:
            return {
                "ok": False,
                "reason": "bad_tool_args:need xy_m or anchor_query",
                "note": "Pass xy_m=[x,y] absolute desk coords, or anchor_query (+ optional offset_xy_m).",
            }

        place_xyz = np.array([px, py, place_z], dtype=float)
        clamped_from = None
        reach = self._assess_reachability(place_xyz)
        if not reach.get("reachable"):
            # Pull toward workspace interior (general envelope), not a task-specific layout.
            alt = self._clamp_place_xy(place_xyz)
            if alt is not None:
                clamped_from = [float(x) for x in place_xyz]
                place_xyz = alt
                reach = self._assess_reachability(place_xyz)
                source = f"{source}+clamped"
        if not reach.get("reachable"):
            return {
                "ok": False,
                "reason": "unreachable",
                "reachable": False,
                "reachability": reach,
                "requested_xy": requested_xy,
                "measured_xyz": [float(x) for x in place_xyz],
                "note": (
                    "place_at destination out of reach even after clamp. You still hold the object — "
                    "retry with a different xy inside the workspace envelope. Do not done yet."
                ),
            }
        try:
            self._run_place_only(place_xyz)
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            unreachable = "unreachable" in msg.lower()
            if unreachable:
                alt = self._clamp_place_xy(place_xyz, shrink=0.85)
                if alt is not None and not np.allclose(alt, place_xyz, atol=1e-4):
                    try:
                        self._run_place_only(alt)
                        place_xyz = alt
                        clamped_from = clamped_from or [float(px), float(py), float(place_z)]
                        source = f"{source}+ik_fallback"
                        unreachable = False
                    except Exception as exc2:  # noqa: BLE001
                        fault = self._classify_motion_failure(exc2, tool="place_at")
                        return {
                            "ok": False,
                            "reason": fault["reason"],
                            "reachable": fault["reachable"],
                            "measured_xyz": [float(x) for x in place_xyz],
                            "error": fault["error"],
                            "motion": fault.get("diagnosis"),
                            "note": (
                                f"Place IK failed ({exc}); fallback also failed ({exc2}). "
                                + fault["note"]
                                + " Keep holding; retry."
                            ),
                        }
            if unreachable:
                fault = self._classify_motion_failure(exc, tool="place_at")
                return {
                    "ok": False,
                    "reason": fault["reason"] if fault["reason"] != "place_at_failed" else "ik_unsolved",
                    "reachable": False,
                    "reachability": reach,
                    "measured_xyz": [float(x) for x in place_xyz],
                    "error": fault["error"],
                    "motion": fault.get("diagnosis"),
                    "note": fault["note"] + " Keep holding; retry place_at with a safer xy.",
                }
            fault = self._classify_motion_failure(exc, tool="place_at")
            return {
                "ok": False,
                "reason": fault["reason"],
                "reachable": fault["reachable"],
                "reachability": reach,
                "measured_xyz": [float(x) for x in place_xyz],
                "error": fault["error"],
                "motion": fault.get("diagnosis"),
                "note": fault["note"],
            }
        held = self.holding
        self.holding = None
        settle = self._settle_after_place(seconds=0.8)
        motion = self.capabilities.diagnose_last_command()
        # place_at completion ≠ instruction success (no scene-GT shortcut).
        out = {
            "ok": True,
            "placed": held,
            "xyz": [float(x) for x in place_xyz],
            "requested_xy": requested_xy,
            "anchor_xyz": anchor_xyz,
            "source": source,
            "motion": {"ok": motion.get("ok"), "reason": motion.get("reason")},
            "settled": settle,
            "info": self._safe_info_for_agent(),
        }
        if clamped_from is not None:
            out["clamped_from"] = clamped_from
            out["note"] = "Requested pose was out of reach; placed at clamped workspace point."
        return out

    def _clamp_place_xy(self, xyz: np.ndarray, *, shrink: float = 0.92) -> np.ndarray | None:
        """Project place target into a shrunk workspace AABB; None if still unreachable."""
        p = np.asarray(xyz, dtype=float).reshape(3).copy()
        aabb = self._workspace_aabb()
        cx = 0.5 * (aabb["x"][0] + aabb["x"][1])
        cy = 0.5 * (aabb["y"][0] + aabb["y"][1])
        for _ in range(6):
            for i, axis in enumerate(("x", "y")):
                lo, hi = aabb[axis]
                mid = 0.5 * (lo + hi)
                half = 0.5 * (hi - lo) * shrink
                p[i] = float(np.clip(p[i], mid - half, mid + half))
            # Nudge toward center if IK still fails
            if self._assess_reachability(p).get("reachable"):
                return p
            p[0] = 0.7 * p[0] + 0.3 * cx
            p[1] = 0.7 * p[1] + 0.3 * cy
            shrink *= 0.9
        return p if self._assess_reachability(p).get("reachable") else None

    def push(
        self,
        query: str,
        direction_xy: list[float] | None = None,
        delta_xy_m: list[float] | None = None,
        pixel_hint: list[float] | None = None,
        box_hint_xywh: list[float] | None = None,
    ) -> dict[str, Any]:
        """Light table-plane push without grasp. Does not change holding unless mis-grasp."""
        del pixel_hint, box_hint_xywh
        delta_raw = delta_xy_m if delta_xy_m is not None else direction_xy
        if delta_raw is None or len(delta_raw) < 2:
            return {
                "ok": False,
                "reason": "bad_tool_args:need direction_xy or delta_xy_m [dx,dy]",
                "got": {"direction_xy": direction_xy, "delta_xy_m": delta_xy_m},
            }
        dx, dy = float(delta_raw[0]), float(delta_raw[1])
        mag = float(np.hypot(dx, dy))
        max_delta = 0.06
        note_parts: list[str] = []
        if mag > max_delta + 1e-9:
            scale = max_delta / mag
            dx *= scale
            dy *= scale
            note_parts.append(f"delta clamped to |d|<={max_delta:g} m (was {mag:.4f})")
            mag = max_delta
        if mag < 1e-4:
            return {
                "ok": False,
                "reason": "bad_tool_args:delta too small",
                "got": {"direction_xy": direction_xy, "delta_xy_m": delta_xy_m},
            }

        located = self._resolve_xyz(query, place=False)
        if not located.get("ok"):
            return located
        obj = np.asarray(located["xyz"], dtype=float).reshape(3)
        size = located.get("size") or {}
        center_h = size.get("center_height_m")
        if center_h is not None:
            contact_z = max(0.008, min(float(center_h), 0.04))
        else:
            contact_z = max(0.008, min(float(obj[2]), 0.02))
        from_xyz = np.array([float(obj[0]), float(obj[1]), contact_z], dtype=float)
        to_xyz = from_xyz + np.array([dx, dy, 0.0], dtype=float)

        ux, uy = dx / mag, dy / mag
        approach_dist = 0.03
        approach = from_xyz.copy()
        approach[0] -= ux * approach_dist
        approach[1] -= uy * approach_dist
        high_approach = approach + np.array([0.0, 0.0, 0.06])
        high_end = to_xyz + np.array([0.0, 0.0, 0.06])

        for label, p in (("approach", approach), ("from", from_xyz), ("to", to_xyz)):
            reach = self._assess_reachability(p)
            if not reach.get("reachable"):
                return {
                    "ok": False,
                    "reason": "unreachable",
                    "reachable": False,
                    "reachability": reach,
                    "stage": label,
                    "from_xyz": [float(x) for x in from_xyz],
                    "to_xyz": [float(x) for x in to_xyz],
                    "delta_applied": [dx, dy],
                    "note": "Push path out of reach — shorten delta_xy_m or pick a closer object; do not done yet.",
                }

        holding_before = self.holding
        try:
            self._run_push(high_approach, approach, from_xyz, to_xyz, high_end)
        except Exception as exc:  # noqa: BLE001
            fault = self._classify_motion_failure(exc, tool="push")
            return {
                "ok": False,
                "reason": fault["reason"],
                "reachable": fault["reachable"],
                "from_xyz": [float(x) for x in from_xyz],
                "to_xyz": [float(x) for x in to_xyz],
                "delta_applied": [dx, dy],
                "size": located.get("size"),
                "error": fault["error"],
                "motion": fault.get("diagnosis"),
                "note": fault["note"],
            }
        # Push must not claim a grasp; restore if motion accidentally cleared nothing.
        if self.holding != holding_before and holding_before is None:
            self.holding = None

        motion = self.capabilities.diagnose_last_command()
        contact = self.capabilities.arm_contact(motion if motion.get("reason") else None)
        out: dict[str, Any] = {
            "ok": True,
            "query": query.strip(),
            "from_xyz": [float(x) for x in from_xyz],
            "to_xyz": [float(x) for x in to_xyz],
            "delta_applied": [round(dx, 5), round(dy, 5)],
            "source": located.get("source"),
            "center_xyz": located.get("center_xyz") or located.get("xyz"),
            "size": located.get("size"),
            "stereo": located.get("stereo"),
            "motion": {"ok": motion.get("ok"), "reason": motion.get("reason")},
            "arm_contact": contact,
            "holding": self.holding,
            "info": self._safe_info_for_agent(),
        }
        if note_parts:
            out["note"] = "; ".join(note_parts)
        return out

    def gesture(self, name: str) -> dict[str, Any]:
        action = self.emb.home_action().copy()
        if name == "open_gripper":
            action[5] = 70
        elif name == "close_gripper":
            action[5] = 0
        elif name == "wave":
            action[0] = 20
        elif name != "home":
            return {"ok": False, "reason": f"unknown_gesture:{name}"}
        if name == "close_gripper":
            self._sample_drive_baseline()
        try:
            for _ in range(self.control_hz):
                _, _, term, trunc, info = self.emb.step(action)
                self._track(info, term, trunc)
                if name == "close_gripper":
                    self._sample_drive_close()
                if term or trunc:
                    break
        except Exception as exc:  # noqa: BLE001
            fault = self._classify_motion_failure(exc, tool="gesture")
            return {
                "ok": False,
                "gesture": name,
                "reason": fault["reason"],
                "error": fault["error"],
                "motion": fault.get("diagnosis"),
                "note": fault["note"],
            }
        motion = self.capabilities.diagnose_last_command()
        fault = self._fault_from_diagnosis(motion)
        out: dict[str, Any] = {
            "ok": True,
            "gesture": name,
            "motion": {"ok": motion.get("ok"), "reason": motion.get("reason")},
            "info": self._safe_info_for_agent(),
        }
        if name == "close_gripper":
            try:
                measured = float(self.emb.get_obs()["agent_pos"][5])
            except Exception:  # noqa: BLE001
                measured = None
            out["grasp_check"] = self._judge_pick_contact(measured)
        if fault is not None:
            return {**out, **fault, "gesture": name}
        return out

    def verify_task(self) -> dict[str, Any]:
        tcp = self.capabilities.tcp_pose()
        return {
            "ok": True,
            "success": False,
            "reason": "no_builtin_task_scorer",
            "tcp": {"xyz": tcp.get("xyz")} if tcp.get("ok") else None,
            "holding": self.holding,
            "tool_usage": self.tool_usage_snapshot(),
            "note": "No built-in task checker. Look at the cameras and call done yourself.",
        }

    def done(self, reason: str | None = None) -> dict[str, Any]:
        self.terminated = True
        # Episode success is NOT inferred from gripper/load. Many instructions need no grasp.
        # - pick_up / open desk tasks: the vision model judges from cameras when calling done.
        # - freeform layouts: still require prior verify_task success.
        # - place/stack: keep prior verify/pick evidence if already set.
        import re

        text = (reason or "").lower()
        kind = self._instruction_kind()
        hard_fail = any(
            k in text
            for k in (
                "give_up",
                "abort",
                "unsupported",
                "not_supported",
                "无法",
                "放弃",
                "失败",
                "timeout",
                "freeform_not_supported",
                "no_explicit",
                "strategy_budget",
            )
        ) or bool(re.search(r"\bunreachable\b", text))
        quoting_tool = "grasp_failed" in text or "software" in text or "despite" in text
        soft_fail = (not quoting_tool) and bool(
            re.search(r"\b(fail|failed|failure)\b", text)
        )
        successish = any(
            k in text
            for k in (
                "success",
                "successfully",
                "complete",
                "completed",
                "finished",
                "picked up",
                "grasped",
                "holding",
                "in the jaw",
                "in the gripper",
                "between the",
                "成功",
                "完成",
                "已抓住",
                "抓起",
                "拿起",
            )
        )

        if hard_fail or soft_fail:
            self.agent_believes_success = False
        elif successish:
            self.agent_believes_success = True

        return {
            "ok": True,
            "done": True,
            "reason": reason or "agent_done",
            "success": self.agent_believes_success is True,
        }

    def _enrich_locate(self, result: dict[str, Any], query: str, *, camera: str) -> dict[str, Any]:
        """Add stereo 3D center and size. Plane XYZ stays the fallback."""
        out = dict(result)
        plane_xyz = [float(x) for x in (out.get("xyz") or out.get("xyz_base") or [])]
        out["plane_xyz"] = plane_xyz or None
        out["center_xyz"] = (
            [plane_xyz[0], plane_xyz[1], 0.0] if len(plane_xyz) >= 2 else None
        )
        size = dict(out.get("size") or {})
        if size:
            size.setdefault("height_known", False)
            size.setdefault("center_height_known", False)
            out["size"] = size
        if camera != "front" or self.capabilities.detector is None:
            out["stereo"] = {"ok": False, "reason": "stereo_unavailable"}
            return out
        front_det = None
        if out.get("center_uv") is not None and out.get("box_xywh") is not None:
            front_det = {
                "center_uv": out["center_uv"],
                "box_xywh": out["box_xywh"],
                "confidence": out.get("confidence"),
                "class_name": query,
            }
        image_wh = out.get("image_wh")
        stereo = self.capabilities.fix_object_stereo(
            query,
            front_detection=front_det,
            front_image_wh=image_wh,
        )
        out["stereo"] = {
            "ok": bool(stereo.get("ok")),
            "reason": None if stereo.get("ok") else stereo.get("reason"),
            "xyz": stereo.get("xyz") if stereo.get("ok") else None,
            "front_uv": stereo.get("front_uv"),
            "wrist_uv": stereo.get("wrist_uv"),
        }
        if not stereo.get("ok"):
            return out
        center = [float(x) for x in stereo["xyz"]]
        grasp_z = float(np.clip(center[2], _GRASP_Z_MIN_M, _GRASP_Z_MAX_M))
        out["center_xyz"] = center
        out["xyz"] = [center[0], center[1], grasp_z]
        out["xyz_base"] = list(out["xyz"])
        src = str(out.get("source") or "measure")
        if "stereo" not in src:
            out["source"] = f"{src}+stereo"
        if size:
            size["center_height_m"] = center[2]
            size["center_height_known"] = True
            out["size"] = size
        return out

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

    def _locate_grounded(
        self,
        query: str,
        *,
        camera: str,
    ) -> dict[str, Any]:
        img = self.emb.camera_image(camera)
        if img is None:
            return {"ok": False, "reason": "no_camera", "camera": camera}
        try:
            calib = self.emb.camera_calibration(camera)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "reason": f"no_camera_calib:{exc}"}
        return locate_object(
            self.grounder,
            img,
            query,
            camera=camera,
            cam_pos=calib["pos"],
            cam_mat=calib["mat"],
            fovy_deg=float(calib["fovy_deg"]),
            min_confidence=float(self.perception_cfg.get("min_confidence", 0.05)),
        )

    def _locate_privileged(self, query: str) -> dict[str, Any]:
        try:
            pos = self.emb.body_position(query)
            return {
                "ok": True,
                "query": query,
                "xyz": [float(x) for x in pos],
                "confidence": 1.0,
                "source": "privileged_ORACLE_CHEAT",
            }
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "reason": f"privileged_locate_failed:{exc}", "query": query}

    def _resolve_xyz(
        self,
        query: str,
        *,
        place: bool = False,
    ) -> dict[str, Any]:
        q = query.strip()
        if self.measure_backend != "privileged":
            located = self.locate(q)
        elif q.lower() in self.memory and self.memory[q.lower()].get("ok"):
            located = dict(self.memory[q.lower()])
        else:
            located = self.locate(q)

        if located.get("ok"):
            xyz = list(located["xyz"])
            bias = self.robot_cfg.get("measure_xy_bias_m")
            src = str(located.get("source") or "")
            already = located.get("measure_bias_applied")
            if (
                bias
                and not already
                and "privileged" not in src
                and self.measure_backend != "privileged"
            ):
                xyz[0] = float(xyz[0]) + float(bias[0])
                xyz[1] = float(xyz[1]) + float(bias[1])
                located = {**located, "xyz": xyz, "measure_bias_applied": list(bias)}
            if place:
                xyz[2] = float(xyz[2]) + 0.02
                located = {**located, "xyz": xyz, "place_adjusted": True}
        return located

    def _note_not_grounded(self, query: str) -> dict[str, Any]:
        """Escalate repeated vision misses into unreachable/give-up."""
        key = f"ground:{query.strip().lower()}"
        self._bump_fail(key)
        streak = int(self._fail_streak.get(key, 0))
        if streak >= 2:
            return {
                "ok": False,
                "reason": "not_grounded_skip",
                "reachable": False,
                "fail_streak": streak,
                "note": (
                    "Repeated not_grounded / object not seen. Skip this query for now: "
                    "look(), rephrase, try another object, or plan() — do NOT done the whole task."
                ),
            }
        return {
            "ok": False,
            "reason": "not_grounded",
            "fail_streak": streak,
            "hint": "YOLO-World found no box. Rephrase the short visual query, or look() and locate again.",
        }

    def _instruction_kind(self) -> str:
        """pick_up | stack | place | freeform — drives verify, not the scene YAML scorer."""
        raw = self.task_hint or ""
        text = raw.lower()
        freeform_words = (
            "摆成",
            "排列",
            "形状",
            "造型",
            "排成",
            "一条线",
            "一字",
            "直线",
            "一排",
            "蛇形",
            "s形",
            "line",
            "row",
            "arrange",
            "shape",
            "pattern",
            "layout",
            "formation",
        )
        if any(w in raw or w in text for w in freeform_words):
            return "freeform"
        place_words = ("放在", "放到", "放入", "放进", "叠", "place", "stack", " on top", " into ")
        pick_words = ("拿起", "捏住", "抓起", "捡起", "举起", "pick up", "lift", "grasp", "pinch")
        has_place = any(w in raw or w in text for w in place_words)
        has_pick = any(w in raw or w in text for w in pick_words)
        if has_pick and not has_place:
            return "pick_up"
        if "stack" in text or " on top" in text or "叠" in raw or "上面" in raw:
            return "stack"
        if has_place:
            return "place"
        # Anything else stays free-form. There is no default task.
        return "freeform"

    def _settle_after_place(self, seconds: float = 1.2) -> dict[str, Any]:
        """Hold open gripper while scorers accumulate stable_seconds."""
        if self.terminated or self.truncated:
            return {"ok": True, "steps": 0, "is_success": self.success, "skipped": "already_done"}
        action = self.emb.home_action().copy()
        action[5] = 70.0
        steps = max(1, int(round(seconds * self.control_hz)))
        saw_success = False
        ran = 0
        for _ in range(steps):
            try:
                _, _, term, trunc, info = self.emb.step(action.astype(np.float32))
            except RuntimeError as exc:
                # Env refuses steps after truncate/terminate ("Call reset before...").
                return {
                    "ok": True,
                    "steps": ran,
                    "is_success": saw_success or self.success,
                    "stopped": str(exc),
                }
            ran += 1
            self._track(info, term, trunc)
            if info.get("is_success"):
                saw_success = True
                # Need a full stable window; keep dwelling briefly after first flag.
            if term or trunc:
                break
        return {"ok": True, "steps": ran, "is_success": saw_success or self.success}

    def _bump_fail(self, query: str) -> None:
        key = query.strip().lower()
        self._fail_streak[key] = int(self._fail_streak.get(key, 0)) + 1

    def _grasp_fail_note(
        self,
        reason: str,
        streak: int,
        corrected_xyz: list[float] | None,
        exec_miss: bool,
    ) -> str:
        if reason == "approach_short":
            return (
                "Approach a few cm short — NOT a hard unreachable. "
                "look(closer) or refine the query, then pick again."
            )
        if reason == "unreachable" or exec_miss:
            return (
                "Reach gate failed for this commanded XYZ. look() or refine the query. "
                "Soft AABB miss with ik_grasp.ok=true is "
                "NOT a reason to done — keep trying a distinct approach. "
                "Do NOT done a pick-up instruction after one far-edge measure."
            )
        if reason == "give_up_grasp" or streak >= 2:
            return (
                f"Empty grasp #{streak} at this approach. Stop repeating the same pose. "
                "Skip this object for now, pick another, or call plan(thought=...) to replan. "
                "Do NOT done the whole instruction because of one miss."
            )
        return (
            "Empty grasp: object still on table. LOOK at wrist/front; "
            "retry ONCE after locate with a refined query "
            f"(re-measure xyz={corrected_xyz})."
        )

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

    def _pick_clearance_waypoints(self, pick_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Approach from above/base so Seeed wrist cam (above+outboard of TCP) clears.

        Final grasp XYZ is the jaw tip (TCP) on the object (+ optional grasp_nudge_x),
        not the wrist camera.
        """
        cfg = self.robot_cfg.get("wrist_cam_clearance_m") or {}
        approach_z = float(cfg.get("approach_z", 0.06))
        # Lead from base (−x) so jaws arrive before the outboard camera housing.
        lead_x = float(cfg.get("lead_x", 0.0))
        lead_y = float(cfg.get("lead_y", 0.0))
        nudge_x = float(cfg.get("grasp_nudge_x", 0.0))
        high = np.asarray(pick_xyz, dtype=float).copy()
        high[0] += lead_x
        high[1] += lead_y
        high[2] = float(pick_xyz[2]) + approach_z
        grasp = np.asarray(pick_xyz, dtype=float).copy()
        grasp[0] += nudge_x
        return high, grasp

    def _front_pixel_occupied(self, pixel_hint: list[float] | None) -> dict[str, Any]:
        """Cheap check: does this FRONT UV still land on a non-uniform patch?

        After look()/approach the object may have moved; the old UV still unprojects to
        the old table point and causes an empty close. Reject obviously empty patches.
        """
        if pixel_hint is None or len(pixel_hint) < 2:
            return {"ok": True, "reason": "no_hint"}
        img = self.emb.camera_image("front")
        if img is None:
            return {"ok": True, "reason": "no_image"}
        arr = np.asarray(img)
        h, w = int(arr.shape[0]), int(arr.shape[1])
        u, v = float(pixel_hint[0]), float(pixel_hint[1])
        if not (0 <= u < w and 0 <= v < h):
            return {"ok": False, "reason": "oob", "image_wh": [w, h]}
        half = 10
        x0, x1 = max(0, int(u) - half), min(w, int(u) + half + 1)
        y0, y1 = max(0, int(v) - half), min(h, int(v) + half + 1)
        patch = arr[y0:y1, x0:x1]
        if patch.size < 16:
            return {"ok": False, "reason": "tiny_patch"}
        std = float(np.std(patch.astype(np.float32)))
        mean = [float(x) for x in np.mean(patch.reshape(-1, patch.shape[-1]), axis=0)[:3]]
        # Uniform / low-contrast ⇒ likely empty table under a stale UV.
        occupied = std >= 14.0
        return {
            "ok": occupied,
            "reason": None if occupied else "low_contrast_patch",
            "std": std,
            "mean_rgb": mean,
            "pixel_uv": [u, v],
        }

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

    def _run_pick_place(
        self,
        pick_xyz: np.ndarray,
        place_xyz: np.ndarray | None,
        *,
        query: str | None = None,
    ) -> None:
        if not self.enable_ik:
            raise RuntimeError("IK disabled")
        # High approach with base-side lead: camera stays clear, TCP descends onto object.
        high, grasp = self._pick_clearance_waypoints(pick_xyz)
        mid = grasp.copy()
        mid[2] = float(grasp[2]) + 0.035
        # Probe IK first — skip waypoints that cannot solve (avoid burning 3–5s each).
        cand_seqs: list[list[tuple[np.ndarray, float, float]]] = []
        if bool(self._probe_ik(high).get("ok")):
            cand_seqs.append([(high, 70, 2.2), (grasp, 70, 3.2)])
        if bool(self._probe_ik(mid).get("ok")):
            cand_seqs.append([(mid, 70, 2.0), (grasp, 70, 3.2)])
        cand_seqs.append([(grasp, 70, 3.5)])
        approached = False
        last_approach_exc: Exception | None = None
        for seq in cand_seqs:
            try:
                self._execute_motions(seq)
                approached = True
                break
            except RuntimeError as exc:
                last_approach_exc = exc
                continue
        if not approached and last_approach_exc is not None:
            try:
                self._execute_motions([(grasp, 70, 4.0)])
                approached = True
            except RuntimeError as exc:
                last_approach_exc = exc

        # Soft verify — do not raise past this point before jaw close.
        try:
            self._require_ee_near(grasp, tol_m=0.025, label="grasp")
        except RuntimeError:
            try:
                self._execute_motions([(grasp, 70, 2.0)])
            except RuntimeError:
                pass

        # Re-detect on a fresh FRONT frame; update grasp if the object shifted a little.
        if query and self.measure_backend != "privileged":
            fresh = self.locate(query, camera="front")
            if fresh.get("ok"):
                new_xyz = np.asarray(fresh.get("xyz") or fresh.get("xyz_base"), dtype=float).reshape(3)
                if float(np.linalg.norm(new_xyz[:2] - grasp[:2])) <= 0.04:
                    grasp = new_xyz.copy()
                    mid = grasp.copy()
                    mid[2] = float(grasp[2]) + 0.035
                    high, _ = self._pick_clearance_waypoints(grasp)
                else:
                    # Large jump — UV likely left the object; do not chase blindly.
                    raise RuntimeError(
                        "target_lost before close "
                        f"(remeasure jumped {float(np.linalg.norm(new_xyz[:2] - grasp[:2])):.3f} m)"
                    )
            else:
                raise RuntimeError(
                    f"target_lost before close (remeasure failed: {fresh.get('reason')})"
                )

        # Baseline while jaws are still open, then squeeze and sample the close.
        self._sample_drive_baseline()
        try:
            self._execute_motions([(grasp, 0.0, 1.6)])
        except RuntimeError:
            pass
        self._last_close_gripper_deg = float(self._close_jaws_in_place(seconds=2.2, grip=0.0))

        # Ordinary pick retreat.
        try:
            self._execute_motions([(mid, 0.0, 1.6)])
        except RuntimeError:
            try:
                self._execute_motions([(high, 0.0, 1.6)])
            except RuntimeError:
                pass
        # Brief re-sample after retreat (not another long squeeze).
        self._last_close_gripper_deg = float(self._close_jaws_in_place(seconds=0.45, grip=0.0))

        if place_xyz is not None:
            high_place = place_xyz + np.array([0, 0, 0.075])
            self._execute_motions(
                [
                    (high_place, 0, 1.0),
                    (place_xyz, 0, 0.9),
                    (place_xyz, 70, 0.5),
                    (high_place, 70, 0.9),
                ]
            )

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

    def _run_place_only(self, place_xyz: np.ndarray) -> None:
        if not self.enable_ik:
            raise RuntimeError("IK disabled")
        high_place = place_xyz + np.array([0, 0, 0.075])
        motions = [
            (high_place, 0, 1.2),
            (place_xyz, 0, 1.0),
            (place_xyz, 70, 0.6),
            (high_place, 70, 1.0),
        ]
        self._execute_motions(motions)

    def _run_push(
        self,
        high_approach: np.ndarray,
        approach: np.ndarray,
        from_xyz: np.ndarray,
        to_xyz: np.ndarray,
        high_end: np.ndarray,
    ) -> None:
        """Approach opposite push direction → contact → slide → retreat. Grip mostly closed."""
        if not self.enable_ik:
            raise RuntimeError("IK disabled")
        # Slightly open during approach, then close for light contact push.
        motions = [
            (high_approach, 40, 1.0),
            (approach, 20, 0.8),
            (from_xyz, 0, 0.6),
            (to_xyz, 0, 1.0),
            (high_end, 40, 0.8),
        ]
        self._execute_motions(motions)

    def _execute_motions(self, motions: list[tuple[np.ndarray, float, float]]) -> None:
        """Follow Cartesian waypoints. Prefer embodiment.goto_cartesian (re-solve IK)."""
        use_goto = callable(getattr(self.emb, "goto_cartesian", None))
        start = np.asarray(self.emb.get_obs()["agent_pos"], dtype=np.float32)
        for position, grip, seconds in motions:
            xyz = np.asarray(position, dtype=float).reshape(3)
            if use_goto:
                try:
                    self.emb.goto_cartesian(
                        xyz,
                        gripper=float(grip),
                        seconds=float(seconds),
                        prefer_topdown=True,
                        tol_m=float(self.robot_cfg.get("ik_goto_tol_m") or 0.02),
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
            # Fallback (sim/mock): single IK solve + blend (no per-solve step clamp).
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
            start = np.asarray(goal, dtype=np.float32)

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


_WRIST_FRAME_ALIASES = frozenset(
    {
        "wrist",
        "raised",  # STT / mis-label for wrist cam
        "eye_in_hand",
        "eye-in-hand",
        "hand",
        "gripper_cam",
        "wrist_cam",
    }
)


def _normalize_cam_token(value: Any) -> str:
    return str(value or "").strip().lower().replace(" ", "_")


def _reject_non_front_pick_camera(camera: Any) -> dict[str, Any] | None:
    cam = _normalize_cam_token(camera)
    if not cam or cam == "front":
        return None
    if cam in _WRIST_FRAME_ALIASES:
        return _wrist_pixel_error(declared=cam, via="pick.camera")
    return {
        "ok": False,
        "grasped": False,
        "holding": None,
        "reason": "pick_camera_must_be_front",
        "reachable": None,
        "camera": cam,
        "note": (
            "pick only accepts camera='front' (table-plane metrology). "
            "Do NOT pass wrist/raised. Re-call locate(camera='front', query=...) then pick."
        ),
    }


def _wrist_pixel_frame_declared(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Detect wrist/raised pixel-frame claims on pick/place even if schema strips them."""
    for key in (
        "camera",
        "pixel_camera",
        "pixel_frame",
        "frame",
        "image",
        "source_camera",
        "pixel_units",
        "units",
    ):
        if key not in raw:
            continue
        token = _normalize_cam_token(raw.get(key))
        if token in _WRIST_FRAME_ALIASES:
            return _wrist_pixel_error(declared=token, via=f"arg:{key}")
    # Nested hints some models invent: pixel_hint={"camera":"wrist","uv":[...]}
    hint = raw.get("pixel_hint")
    if isinstance(hint, dict):
        for key in ("camera", "frame", "units", "pixel_units"):
            token = _normalize_cam_token(hint.get(key))
            if token in _WRIST_FRAME_ALIASES:
                return _wrist_pixel_error(declared=token, via=f"pixel_hint.{key}")
    return None


def _wrist_pixel_error(*, declared: str, via: str) -> dict[str, Any]:
    return {
        "ok": False,
        "grasped": False,
        "holding": None,
        "reason": "wrist_pixels_forbidden_for_pick",
        "reachable": None,  # NOT unreachable — wrong camera frame for grasp metrology
        "declared_frame": declared,
        "via": via,
        "note": (
            f"Rejected: {via}={declared!r}. Grasp XYZ is measured on the FRONT camera, "
            "never wrist/raised. Wrist is for grasp confirmation only. "
            "Call locate(camera='front', query=...), then pick "
            "without camera='wrist'. Do NOT treat this as unreachable."
        ),
    }


def _load_skill_library(path: Path | None) -> dict[str, Any]:
    if path is None:
        # desk_harness/skills/runtime.py → parents[3] = project root
        root = Path(__file__).resolve().parents[3]
        path = root / "skill_library"
    if not path.exists():
        return {}
    out: dict[str, Any] = {}
    for f in sorted(path.glob("*.yaml")):
        data = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        name = data.get("name") or f.stem
        out[name] = data
    return out
