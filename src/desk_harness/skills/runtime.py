from __future__ import annotations

import inspect
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from desk_harness.adapters.embodiment.base import Embodiment
from desk_harness.capabilities.api import HarnessCapabilities
from desk_harness.capabilities.usage import ToolCallLedger
from desk_harness.perception.grounding.factory import build_grounder
from desk_harness.skills.actions import ActionOps
from desk_harness.skills.guards import (
    wrist_pixel_frame_declared as _wrist_pixel_frame_declared,
)
from desk_harness.skills.library import load_skill_library
from desk_harness.skills.locate_ops import LocateOps
from desk_harness.skills.motion import MotionOps


class _LockedEmbodiment:
    """Serialize embodiment calls. MuJoCo render and IK are not thread-safe."""

    def __init__(self, inner: Embodiment, lock: threading.RLock):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_lock", lock)

    @property
    def name(self) -> str:
        return getattr(self._inner, "name", "embodiment")

    def __getattr__(self, item: str) -> Any:
        attr = getattr(self._inner, item)
        if not callable(attr):
            return attr

        def locked(*args: Any, **kwargs: Any) -> Any:
            with self._lock:
                return attr(*args, **kwargs)

        locked.__name__ = getattr(attr, "__name__", item)
        try:
            locked.__signature__ = inspect.signature(attr)  # type: ignore[attr-defined]
        except (TypeError, ValueError):
            pass
        return locked


class SkillRuntime(LocateOps, ActionOps, MotionOps):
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
        self._emb_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self.emb = _LockedEmbodiment(embodiment, self._emb_lock)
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
            self.emb, robot_cfg=self.robot_cfg, detector=detector
        )
        self.memory: dict[str, dict[str, Any]] = {}
        self.holding: str | None = None
        self.last_info: dict[str, Any] = {}
        self.terminated = False
        self.truncated = False
        self.success = False
        self.agent_believes_success = False
        self.skill_docs = load_skill_library(skill_library_dir)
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
        self._post_pick_measure: dict[str, Any] | None = None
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

    def plan(self, thought: str) -> dict[str, Any]:
        """Agent-authored scratchpad — harness never injects task-specific layouts."""
        text = (thought or "").strip()
        if not text:
            return {"ok": False, "reason": "empty_plan"}
        prev = None
        with self._state_lock:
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

        # The model ends the instruction after looking at the camera. A done
        # without failure language is that judgment. Success words are optional.
        if hard_fail or soft_fail:
            self.agent_believes_success = False
        else:
            self.agent_believes_success = True

        return {
            "ok": True,
            "done": True,
            "reason": reason or "agent_done",
            "success": self.agent_believes_success is True,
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

