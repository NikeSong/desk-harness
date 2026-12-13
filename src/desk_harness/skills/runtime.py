from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from desk_harness.adapters.embodiment.base import Embodiment
from desk_harness.perception.color_plane import NOMINAL_CUBE_SIZE
from desk_harness.perception.grounding.factory import build_grounder
from desk_harness.perception.measure import locate_object


class SkillRuntime:
    """Semantic skills. Object identity comes from model query (+ optional pixel hints)."""

    def __init__(
        self,
        embodiment: Embodiment,
        *,
        measure_backend: str = "hybrid",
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
            if measure_backend in {"color_plane", "legacy_color"}:
                backend = "legacy_color"
            else:
                backend = "hybrid"
            self.perception_cfg["backend"] = backend
        self.grounder = build_grounder(self.perception_cfg)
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

    def dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        handlers = {
            "observe_desk": self.observe_desk,
            "locate": self.locate,
            "look": self.look,
            "pick": self.pick,
            "place": self.place,
            "place_at": self.place_at,
            "push": self.push,
            "plan": self.plan,
            "gesture": self.gesture,
            "verify_task": self.verify_task,
            "done": self.done,
        }
        if name not in handlers:
            return {"ok": False, "gated": True, "reason": f"unknown_tool:{name}"}
        import inspect

        fn = handlers[name]
        raw = dict(args or {})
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
        return {
            "ok": True,
            "agent_pos": agent_pos,
            "cameras": sorted(pixels.keys()),
            "instruction": obs.get("instruction"),
            "holding": self.holding,
            "note": (
                "Camera images are attached for vision models. "
                "Call locate(query=..., pixel_hint=[u,v]) to point at the object you see."
            ),
            "skills": list(self.skill_docs.keys()) if self.skill_docs else None,
        }

    def locate(
        self,
        query: str,
        camera: str = "front",
        pixel_hint: list[float] | None = None,
        box_hint_xywh: list[float] | None = None,
    ) -> dict[str, Any]:
        q = query.strip()
        if self.measure_backend == "privileged":
            result = self._locate_privileged(q)
        else:
            result = self._locate_grounded(
                q, camera=camera, pixel_hint=pixel_hint, box_hint_xywh=box_hint_xywh
            )
        if not result.get("ok") and result.get("reason") == "not_grounded":
            return self._note_not_grounded(q)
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
                    "Locate only measures a pose — object is NOT grasped yet. "
                    "Call pick next. If reachable=false, call done(reason='unreachable')."
                )
                if not reach.get("reachable"):
                    note = (
                        "UNREACHABLE: measured pose is outside the SO-101 grasp envelope / IK. "
                        "Call done(reason='unreachable') NOW — do not pick."
                    )
                elif reach.get("near_workspace_limit"):
                    note = (
                        "Near workspace limit — grasp may fail. If pick returns empty grasp, "
                        "treat as unreachable and call done; do not keep retrying."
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
        return obs

    def pick(
        self,
        query: str,
        pixel_hint: list[float] | None = None,
        box_hint_xywh: list[float] | None = None,
        grasp_mode: str = "auto",
    ) -> dict[str, Any]:
        target = self._resolve_xyz(query, pixel_hint=pixel_hint, box_hint_xywh=box_hint_xywh)
        if not target.get("ok"):
            if target.get("reason") == "not_grounded":
                return self._note_not_grounded(query)
            return target
        if float(target.get("confidence") or 0) < float(self.perception_cfg.get("reacquire_confidence", 0.45)):
            if not (pixel_hint or box_hint_xywh):
                return {
                    "ok": False,
                    "reason": "low_confidence_need_vision_hint_or_look",
                    "confidence": target.get("confidence"),
                    "hint": "View the camera image and call locate/pick with pixel_hint=[u,v].",
                }
        center = np.asarray(target["xyz"], dtype=float)
        mode = self._resolve_grasp_mode(query, grasp_mode)
        plate_before = None
        if mode == "rim":
            rim_info = self._rim_grasp_xyz(center, pixel_hint=pixel_hint, query=query)
            xyz = np.asarray(rim_info["xyz"], dtype=float)
            if hasattr(self.emb, "body_position"):
                try:
                    plate_before = np.asarray(self.emb.body_position("plate"), dtype=float).copy()
                except Exception:  # noqa: BLE001
                    plate_before = None
        else:
            rim_info = None
            xyz = center.copy()
            # Top-grasp on a thin plate center almost always skims — steer to rim.
            if self._is_plate_query(query):
                return {
                    "ok": False,
                    "grasped": False,
                    "reason": "need_rim_grasp",
                    "reachable": True,
                    "measured_xyz": target.get("xyz"),
                    "note": (
                        "Center top-grasp cannot pinch a thin plate/box. "
                        "Call pick again with grasp_mode='rim' and pixel_hint on the RIM/edge."
                    ),
                    "source": target.get("source"),
                }

        pre_xy = xyz[:2].copy()
        key = query.strip().lower()
        # Block identical empty-grasp loops (same xyz ±2cm and/or same pixel_hint).
        prev = self._last_failed_pick_xyz.get(key)
        prev_hint = self._last_failed_pick_hint.get(key)
        same_xyz = prev is not None and float(np.linalg.norm(np.asarray(prev[:2]) - pre_xy)) < 0.02
        same_hint = (
            prev_hint is not None
            and pixel_hint is not None
            and len(pixel_hint) >= 2
            and abs(float(prev_hint[0]) - float(pixel_hint[0])) < 1.5
            and abs(float(prev_hint[1]) - float(pixel_hint[1])) < 1.5
        )
        if self._fail_streak.get(key, 0) >= 1 and (same_xyz or same_hint):
            self.holding = None
            streak = self._fail_streak.get(key, 0)
            return {
                "ok": False,
                "grasped": False,
                "holding": None,
                "reason": "give_up_grasp" if streak >= 1 else "repeated_empty_grasp",
                "measured_xyz": target.get("xyz"),
                "pixel_hint": pixel_hint,
                "fail_streak": streak,
                "reachable": False,
                "source": target.get("source"),
                "note": (
                    "Refusing another empty grasp at the same pose. "
                    "Call done(reason='grasp_failed_or_unreachable') NOW — do not pick again."
                ),
            }

        reach = self._assess_reachability(xyz)
        if not reach.get("reachable"):
            self.holding = None
            self._bump_fail(query)
            self._last_failed_pick_xyz[key] = [float(x) for x in xyz]
            self._last_failed_pick_hint[key] = list(pixel_hint) if pixel_hint else None
            return {
                "ok": False,
                "grasped": False,
                "holding": None,
                "reason": "unreachable",
                "reachable": False,
                "reachability": reach,
                "measured_xyz": [float(x) for x in xyz],
                "grasp_mode": mode,
                "fail_streak": self._fail_streak.get(key, 0),
                "note": (
                    "Target is outside the SO-101 grasp envelope / IK cannot reach it. "
                    "Do NOT retry the same pick. Call done(reason='unreachable') and refuse."
                ),
                "source": target.get("source"),
            }

        try:
            if mode == "rim":
                self._run_rim_pick(xyz, center_xy=center[:2])
            else:
                self._run_pick_place(pick_xyz=xyz, place_xyz=None)
        except Exception as exc:  # noqa: BLE001
            self.holding = None
            self._bump_fail(query)
            self._last_failed_pick_xyz[key] = [float(x) for x in xyz]
            self._last_failed_pick_hint[key] = list(pixel_hint) if pixel_hint else None
            msg = str(exc)
            unreachable = "unreachable" in msg.lower() or "ik" in msg.lower()
            return {
                "ok": False,
                "grasped": False,
                "reason": "unreachable" if unreachable else f"pick_failed:{exc}",
                "reachable": not unreachable,
                "reachability": reach,
                "measured_xyz": [float(x) for x in xyz],
                "grasp_mode": mode,
                "note": (
                    "IK/motion failed. If unreachable, call done and refuse — do not keep retrying."
                    if unreachable
                    else "Pick motion raised an error; inspect cameras before retrying once."
                ),
            }

        # After pick skill the EE is at approach height (xyz + 7.5cm), not table contact.
        approach = xyz + np.array([0.0, 0.0, 0.075])
        ee = None
        if hasattr(self.emb, "end_effector_xyz"):
            try:
                ee = self.emb.end_effector_xyz()
            except Exception:  # noqa: BLE001
                ee = None
        ee_err_approach = None
        if ee is not None:
            ee_err_approach = float(np.linalg.norm(np.asarray(ee, dtype=float) - approach))

        # Contact/tactile-style check (not pose GT). Table-plane RGB cannot see lift height.
        contacted = []
        if hasattr(self.emb, "grasped_object_names"):
            try:
                contacted = list(self.emb.grasped_object_names() or [])
            except Exception:  # noqa: BLE001
                contacted = []
        q_l = query.strip().lower()
        # Match contacted body names against query color words (tactile, not pose GT).
        grabbed = False
        for name in contacted:
            nl = str(name).lower()
            if nl in q_l or nl == "plate":
                grabbed = True
                break
            for c in ("red", "blue", "green", "yellow", "orange", "plate"):
                if c in q_l and c == nl:
                    grabbed = True
                    break
        if not grabbed and contacted and self.measure_backend == "privileged":
            grabbed = True  # privileged pick query may be bare color
        if not grabbed and mode == "rim" and self._plate_was_lifted(plate_before):
            grabbed = True
            if "plate" not in contacted:
                contacted = list(contacted) + ["plate"]

        self.memory.pop(key, None)
        self.memory.pop("last", None)
        post = self.locate(query, pixel_hint=None, box_hint_xywh=None)

        if grabbed or contacted:
            self.holding = query.strip()
            self._fail_streak[key] = 0
            self._last_failed_pick_xyz.pop(key, None)
            self._last_failed_pick_hint.pop(key, None)
            self._last_grasp_ok = True
            self._last_grasp_query = query.strip()
            # Lift-only instructions are done once the object is securely grasped.
            if self._instruction_kind() == "pick_up":
                self.agent_believes_success = True
            return {
                "ok": True,
                "grasped": True,
                "holding": self.holding,
                "contact_bodies": contacted,
                "xyz": [float(x) for x in xyz],
                "center_xyz": target["xyz"],
                "grasp_mode": mode,
                "rim": rim_info,
                "post_measure": post.get("xyz"),
                "reachability": reach,
                "ee_error_to_approach_m": ee_err_approach,
                "source": target.get("source"),
                "note": (
                    "Rim pinch contact detected. Confirm on WRIST that the plate/box edge is in the jaws."
                    if mode == "rim"
                    else "Gripper contact detected. Confirm on WRIST camera before place."
                ),
                "info": self._safe_info_for_agent(),
            }

        self.holding = None
        self._bump_fail(query)
        self._last_failed_pick_xyz[key] = [float(x) for x in xyz]
        self._last_failed_pick_hint[key] = list(pixel_hint) if pixel_hint else None
        streak = self._fail_streak.get(key, 0)
        exec_miss = ee_err_approach is not None and ee_err_approach > 0.03
        near_limit = bool(reach.get("near_workspace_limit"))
        # Empty grasp at/near envelope → treat as unreachable so the agent stops.
        if not reach.get("reachable") or exec_miss or (near_limit and streak >= 1):
            reason = "unreachable"
        elif streak >= 2:
            reason = "give_up_grasp"
        else:
            reason = "grasp_failed"
        reachable_flag = bool(reach.get("reachable")) and not exec_miss and reason != "unreachable"
        fail_note = self._grasp_fail_note(reason, streak, post.get("xyz"), exec_miss or near_limit)
        if mode == "rim" or self._is_plate_query(query):
            fail_note = (
                "Rim/edge pinch failed — jaws skimmed the thin dish. "
                "Retry once with pixel_hint on the RIM (not center) and grasp_mode='rim', "
                "or call done if unreachable. " + fail_note
            )
        return {
            "ok": False,
            "grasped": False,
            "holding": None,
            "contact_bodies": contacted,
            "reason": reason,
            "reachable": reachable_flag,
            "reachability": reach,
            "grasp_mode": mode,
            "ee_error_to_approach_m": ee_err_approach,
            "pre_xyz": [float(x) for x in xyz],
            "post_xyz": post.get("xyz"),
            "fail_streak": streak,
            "hint_was": pixel_hint,
            "note": fail_note,
            "source": target.get("source"),
        }

    def place(
        self,
        query: str,
        pixel_hint: list[float] | None = None,
        box_hint_xywh: list[float] | None = None,
    ) -> dict[str, Any]:
        if not self.holding:
            return {
                "ok": False,
                "reason": "not_holding",
                "note": (
                    "No software holding claim. Inspect wrist/front cameras; "
                    "if you see an object in the jaws call pick again, else locate+pick first."
                ),
            }
        dest = self._resolve_xyz(
            query, place=True, pixel_hint=pixel_hint, box_hint_xywh=box_hint_xywh
        )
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
            msg = str(exc)
            unreachable = "unreachable" in msg.lower()
            return {
                "ok": False,
                "reason": "unreachable" if unreachable else f"place_failed:{exc}",
                "reachable": not unreachable,
                "reachability": reach,
                "measured_xyz": dest.get("xyz"),
                "note": (
                    "Keep holding; retry with a closer destination."
                    if unreachable
                    else None
                ),
            }
        held = self.holding
        self.holding = None
        # Stack/place scorers need ~1s of stillness after release; dwell with open gripper.
        settle = self._settle_after_place(seconds=1.2)
        if settle.get("is_success") or self.success:
            self.agent_believes_success = True
        return {
            "ok": True,
            "placed": held,
            "onto": query,
            "xyz": dest["xyz"],
            "source": dest.get("source"),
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
            "note": "Plan stored for this episode. Execute with locate/pick/place_at/push; revise via plan() if needed.",
        }

    def place_at(
        self,
        xy_m: list[float] | None = None,
        anchor_query: str | None = None,
        pixel_hint: list[float] | None = None,
        offset_xy_m: list[float] | None = None,
        z_m: float | None = None,
    ) -> dict[str, Any]:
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

        default_z = 0.02 + NOMINAL_CUBE_SIZE / 2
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
            dest = self._resolve_xyz(
                anchor_query, place=False, pixel_hint=pixel_hint
            )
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
                # Table-like anchors (plate) use place height; else stack-ish above anchor.
                if self._is_plate_query(anchor_query):
                    place_z = default_z
                else:
                    place_z = float(anchor_xyz[2]) + NOMINAL_CUBE_SIZE + 0.003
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
                        return {
                            "ok": False,
                            "reason": "unreachable",
                            "reachable": False,
                            "measured_xyz": [float(x) for x in place_xyz],
                            "note": f"IK place failed ({exc}); fallback also failed ({exc2}). Keep holding; retry.",
                        }
            if unreachable:
                return {
                    "ok": False,
                    "reason": "unreachable",
                    "reachable": False,
                    "reachability": reach,
                    "measured_xyz": [float(x) for x in place_xyz],
                    "note": "Keep holding; retry place_at with a safer xy.",
                }
            return {
                "ok": False,
                "reason": f"place_at_failed:{exc}",
                "reachable": True,
                "reachability": reach,
                "measured_xyz": [float(x) for x in place_xyz],
            }
        held = self.holding
        self.holding = None
        settle = self._settle_after_place(seconds=0.8)
        if settle.get("is_success") or self.success:
            self.agent_believes_success = True
        out = {
            "ok": True,
            "placed": held,
            "xyz": [float(x) for x in place_xyz],
            "requested_xy": requested_xy,
            "anchor_xyz": anchor_xyz,
            "source": source,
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

        located = self._resolve_xyz(
            query, place=False, pixel_hint=pixel_hint, box_hint_xywh=box_hint_xywh
        )
        if not located.get("ok"):
            return located
        obj = np.asarray(located["xyz"], dtype=float).reshape(3)
        contact_z = max(0.008, min(float(obj[2]), 0.02))
        from_xyz = np.array([float(obj[0]), float(obj[1]), contact_z], dtype=float)
        to_xyz = from_xyz + np.array([dx, dy, 0.0], dtype=float)

        ux, uy = dx / mag, dy / mag
        approach_dist = NOMINAL_CUBE_SIZE / 2 + 0.018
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
            msg = str(exc)
            unreachable = "unreachable" in msg.lower()
            return {
                "ok": False,
                "reason": "unreachable" if unreachable else f"push_failed:{exc}",
                "reachable": not unreachable,
                "from_xyz": [float(x) for x in from_xyz],
                "to_xyz": [float(x) for x in to_xyz],
                "delta_applied": [dx, dy],
            }
        # Push must not claim a grasp; restore if motion accidentally cleared nothing.
        if self.holding != holding_before and holding_before is None:
            self.holding = None

        out: dict[str, Any] = {
            "ok": True,
            "query": query.strip(),
            "from_xyz": [float(x) for x in from_xyz],
            "to_xyz": [float(x) for x in to_xyz],
            "delta_applied": [round(dx, 5), round(dy, 5)],
            "source": located.get("source"),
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
        for _ in range(self.control_hz):
            _, _, term, trunc, info = self.emb.step(action)
            self._track(info, term, trunc)
            if term or trunc:
                break
        return {"ok": True, "gesture": name, "info": self._safe_info_for_agent()}

    def verify_task(self) -> dict[str, Any]:
        if self.measure_backend == "privileged":
            return self._verify_privileged()
        return self._verify_camera()

    def done(self, reason: str | None = None) -> dict[str, Any]:
        self.terminated = True
        # Free-form layouts have no GT — if the agent stops without a prior True/False
        # verify bit, treat done as success unless the reason looks like a refusal.
        if self.agent_believes_success is None and self._instruction_kind() == "freeform":
            text = (reason or "").lower()
            failish = any(
                k in text
                for k in ("fail", "unreach", "give_up", "abort", "无法", "放弃", "失败", "timeout")
            )
            self.agent_believes_success = not failish
        return {
            "ok": True,
            "done": True,
            "reason": reason or "agent_done",
            "success": self.agent_believes_success,
        }

    def _locate_grounded(
        self,
        query: str,
        *,
        camera: str,
        pixel_hint: list[float] | None,
        box_hint_xywh: list[float] | None,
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
            pixel_hint=pixel_hint,
            box_hint_xywh=box_hint_xywh,
            min_confidence=float(self.perception_cfg.get("min_confidence", 0.2)),
        )

    def _locate_privileged(self, query: str) -> dict[str, Any]:
        try:
            env = getattr(self.emb, "env", None)
            q = query.lower()
            if ("plate" in q or "盘" in q) and env is not None:
                plate = env.data.body("plate")
                thickness = float(getattr(env.scene_spec, "plate_base_thickness", 0.01) or 0.01)
                half = NOMINAL_CUBE_SIZE / 2
                pos = plate.xpos + plate.xmat.reshape(3, 3) @ np.array([0, 0, thickness + half])
            else:
                # Best-effort: last color word → body name for oracle debug only
                color = None
                for c in ("red", "blue", "green", "yellow", "orange"):
                    if c in q:
                        color = c
                        break
                pos = self.emb.body_position(color or query)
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
        pixel_hint: list[float] | None = None,
        box_hint_xywh: list[float] | None = None,
    ) -> dict[str, Any]:
        q = query.strip()
        if self.measure_backend != "privileged":
            located = self.locate(
                q, pixel_hint=pixel_hint, box_hint_xywh=box_hint_xywh
            )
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
                ql = q.lower()
                if (
                    "plate" in ql
                    or "盘" in q
                    or "碗" in q
                    or "盒" in q
                    or "盖" in q
                    or "container" in ql
                    or "box" in ql
                    or "lid" in ql
                    or "dish" in ql
                    or "bowl" in ql
                    or "淡蓝" in q
                    or "浅蓝" in q
                ):
                    xyz[2] = 0.02 + NOMINAL_CUBE_SIZE / 2
                else:
                    xyz[2] = float(xyz[2]) + NOMINAL_CUBE_SIZE + 0.003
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
                "reason": "give_up_grasp",
                "reachable": False,
                "fail_streak": streak,
                "note": (
                    "Repeated not_grounded / object not seen. Treat as unreachable or wrong target. "
                    "Call done(reason='unreachable') NOW."
                ),
            }
        return {
            "ok": False,
            "reason": "not_grounded",
            "fail_streak": streak,
            "hint": "Vision model should pass pixel_hint/box_hint after viewing the camera image, or rephrase query / look().",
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
            "arrange",
            "shape",
            "pattern",
            "layout",
            "formation",
        )
        if any(w in raw or w in text for w in freeform_words):
            return "freeform"
        place_words = ("放在", "放到", "放入", "放进", "叠", "place", "stack", " on top", " into ", " in the plate")
        pick_words = ("拿起", "捏住", "抓起", "捡起", "举起", "pick up", "lift", "grasp", "pinch")
        has_place = any(w in raw or w in text for w in place_words)
        has_pick = any(w in raw or w in text for w in pick_words)
        if has_pick and not has_place:
            return "pick_up"
        if "stack" in text or " on top" in text or "叠" in raw or "上面" in raw:
            return "stack"
        return "place"

    def _verify_pick_up(self, target: str) -> dict[str, Any]:
        """Success = object securely grasped / plate lifted — not place-into-plate XY."""
        holding_ok = bool(self.holding)
        grasp_ok = bool(self._last_grasp_ok)
        lifted = False
        plate_z = None
        # Plate lift: use sim body height (proprio/contact path already gated pick).
        if self._is_plate_query(target) or self._is_plate_query(self.holding or ""):
            try:
                if hasattr(self.emb, "body_position"):
                    plate_z = float(self.emb.body_position("plate")[2])
                    lifted = plate_z > 0.03
            except Exception:  # noqa: BLE001
                lifted = False
        contacted = []
        if hasattr(self.emb, "grasped_object_names"):
            try:
                contacted = list(self.emb.grasped_object_names() or [])
            except Exception:  # noqa: BLE001
                contacted = []
        contact_ok = bool(contacted)
        success = holding_ok or grasp_ok or lifted or contact_ok
        self.agent_believes_success = success
        return {
            "ok": True,
            "success": success,
            "kind": "pick_up",
            "target": target,
            "holding": self.holding,
            "last_grasp_ok": grasp_ok,
            "contact_bodies": contacted,
            "plate_z": plate_z,
            "lifted": lifted,
            "source": "grasp_verify",
            "note": None
            if success
            else "Pick-up not confirmed — no holding/contact/lift. Inspect wrist camera.",
        }

    def _verify_camera(self) -> dict[str, Any]:
        target, destination = self._infer_task_objects()
        kind = self._instruction_kind()
        if kind == "pick_up":
            # Prefer plate as target when instruction is about 盒子/盖子/盘子.
            if self._is_plate_query(self.task_hint or "") or self._is_plate_query(self.holding or ""):
                target = "plate"
            return self._verify_pick_up(target)
        if kind == "freeform":
            # No GT letter/shape scorer — agent must judge from cameras and call done.
            self.agent_believes_success = None  # type: ignore[assignment]
            return {
                "ok": True,
                "success": None,
                "kind": "freeform",
                "reason": "no_gt_layout",
                "holding": self.holding,
                "note": (
                    "Free-form layout has no automatic scorer. Inspect front/wrist images. "
                    "If the arrangement matches the instruction, call done(reason=...). "
                    "Otherwise keep adjusting with pick/place_at/push — do not loop forever."
                ),
                "source": "freeform_verify",
            }

        img = self.emb.camera_image("front")
        if img is None:
            return {"ok": False, "reason": "no_camera"}
        # Prefer re-locate via grounder for target/destination texts
        t = self.locate(target)
        d = self.locate(destination)
        if not t.get("ok") or not d.get("ok"):
            result = {
                "ok": True,
                "success": False,
                "reason": "verify_not_seen",
                "target": t,
                "destination": d,
                "source": "grounder",
            }
            self.agent_believes_success = False
            return result
        txy = np.asarray(t["xyz"][:2], dtype=float)
        dxy = np.asarray(d["xyz"][:2], dtype=float)
        dist = float(np.linalg.norm(txy - dxy))
        stackish = destination.lower() not in {"plate", "盘", "碗"} and "plate" not in destination.lower()
        # Stacks need tighter XY; plate placements are larger.
        if "plate" in destination.lower() or "盘" in destination:
            thresh = 0.055
        elif stackish:
            thresh = 0.04
        else:
            thresh = 0.035
        success = dist <= thresh
        # Prefer simulator contact success when already accumulated during place settle.
        if self.success or (self.last_info or {}).get("is_success"):
            success = True
        self.agent_believes_success = success
        return {
            "ok": True,
            "success": success,
            "kind": kind,
            "xy_error": dist,
            "threshold": thresh,
            "target": target,
            "destination": destination,
            "target_xyz": t["xyz"],
            "destination_xyz": d["xyz"],
            "source": "grounder_verify",
        }

    def _verify_privileged(self) -> dict[str, Any]:
        info = self.last_info or {}
        success = bool(info.get("is_success"))
        if hasattr(self.emb, "ground_truth_success"):
            success = bool(self.emb.ground_truth_success())
        self.success = success
        self.agent_believes_success = success
        return {"ok": True, "success": success, "source": "privileged_ORACLE_CHEAT"}

    def _infer_task_objects(self) -> tuple[str, str]:
        text = (self.task_hint or "").lower()
        raw = self.task_hint or ""
        zh = {
            "红": "red",
            "蓝": "blue",
            "绿": "green",
            "黄": "yellow",
            "橙": "orange",
        }
        colors = ("red", "blue", "green", "yellow", "orange")
        # Appearance order (NOT palette order) — "blue ... red" must stay blue→red.
        hits: list[tuple[int, str]] = []
        for c in colors:
            idx = text.find(c)
            if idx >= 0:
                hits.append((idx, c))
        for ch, c in zh.items():
            idx = raw.find(ch)
            if idx >= 0 and c not in {x[1] for x in hits}:
                hits.append((idx, c))
        hits.sort(key=lambda x: x[0])
        found = [c for _, c in hits]
        # Explicit English / Chinese patterns
        import re

        for pat, src in (
            (r"pick up the (\w+).*?(?:on top of|onto|on)(?: the)? (\w+)", text),
            (r"place (?:the )?(\w+).*?(?:on top of|onto|on|in)(?: the)? (\w+)", text),
            (r"stack\s+(\w+)\s+on\s+(?:top\s+of\s+)?(?:the\s+)?(\w+)", text),
            (r"把(.{1,6}?)(?:方块|块)?放在(.{1,6}?)(?:方块|块)?(?:上面|上|里|中)", raw),
        ):
            m = re.search(pat, src)
            if not m:
                continue
            a, b = m.group(1), m.group(2)
            for ch, c in zh.items():
                if ch in a:
                    a = c
                if ch in b:
                    b = c
            a = a.strip().lower().replace("cube", "").strip()
            b = b.strip().lower().replace("cube", "").strip()
            if a in colors and (b in colors or b == "plate" or "plate" in b or "盘" in b):
                return a, "plate" if ("plate" in b or "盘" in b) else b
        # 中文「A 放在 B 上面」：按「放/叠」前后切分更稳
        for sep in ("放在", "放到", "叠在", "叠到"):
            if sep in raw and len(found) >= 2:
                left, right = raw.split(sep, 1)
                a = next((zh[ch] for ch in zh if ch in left), None)
                b = next((zh[ch] for ch in zh if ch in right), None)
                if a and b:
                    return a, b
                break
        stackish = (
            "stack" in text
            or " on top of " in text
            or "上面" in raw
            or "之上" in raw
            or "叠" in raw
        )
        if stackish and len(found) >= 2:
            return found[0], found[1]
        if found:
            return found[0], "plate"
        if self.holding:
            return self.holding, "plate"
        return "object", "plate"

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
        if reason == "unreachable" or exec_miss:
            return (
                "Arm did not achieve a secure grasp — treat as UNREACHABLE / out of envelope. "
                "Call done(reason='unreachable') NOW. Do not keep picking the same spot."
            )
        if reason == "give_up_grasp" or streak >= 2:
            return (
                f"Empty grasp #{streak} at the same measured pose. Stop retrying. "
                "Call done(reason='grasp_failed_or_unreachable') and refuse/explain."
            )
        return (
            "Empty grasp: object still on table. LOOK at wrist/front; "
            "retry ONCE with a DIFFERENT in-bounds pixel_hint on the object color "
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
        approach = p + np.array([0.0, 0.0, 0.075])
        ik_grasp = self._probe_ik(p)
        ik_approach = self._probe_ik(approach)
        reachable = bool(inside and ik_grasp.get("ok") and ik_approach.get("ok"))
        return {
            "reachable": reachable,
            "in_workspace_aabb": inside,
            "near_workspace_limit": bool(near_edge or not inside),
            "workspace_margin_m": margins,
            "xyz": [float(x) for x in p],
            "ik_grasp": ik_grasp,
            "ik_approach": ik_approach,
            "envelope": {k: list(v) for k, v in aabb.items()},
        }

    def _probe_ik(self, xyz: np.ndarray) -> dict[str, Any]:
        if not self.enable_ik:
            return {"ok": False, "reason": "ik_disabled"}
        try:
            q = self.emb.solve_ik(np.asarray(xyz, dtype=float), gripper=40.0)
            out: dict[str, Any] = {"ok": True}
            if hasattr(q, "tolist"):
                out["q_deg"] = [round(float(x), 2) for x in list(q)[:6]]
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

    def _is_plate_query(self, query: str) -> bool:
        q = (query or "").lower()
        raw = query or ""
        tokens = (
            "plate",
            "盘",
            "盒",
            "盖",
            "碗",
            "box",
            "lid",
            "dish",
            "bowl",
            "container",
            "淡蓝",
            "浅蓝",
            "cyan",
        )
        return any(t in q or t in raw for t in tokens)

    def _wants_rim_grasp(self, query: str) -> bool:
        raw = query or ""
        q = raw.lower()
        edge_words = ("边沿", "边缘", "边", "捏", "rim", "edge", "pinch")
        if any(w in raw or w in q for w in edge_words):
            return True
        # Thin dish / box / lid language → rim by default.
        return self._is_plate_query(query)

    def _resolve_grasp_mode(self, query: str, grasp_mode: str | None) -> str:
        mode = (grasp_mode or "auto").strip().lower()
        if mode in {"rim", "edge", "pinch"}:
            return "rim"
        if mode in {"top", "center", "cube"}:
            return "top"
        # auto
        return "rim" if self._wants_rim_grasp(query) else "top"

    def _rim_grasp_xyz(
        self,
        center: np.ndarray,
        *,
        pixel_hint: list[float] | None,
        query: str,
    ) -> dict[str, Any]:
        """Offset from plate center to a reachable rim pinch point (top-down jaws)."""
        c = np.asarray(center, dtype=float).reshape(3)
        radius = 0.042
        rim_z = 0.008
        if hasattr(self.emb, "plate_radius_m"):
            try:
                radius = max(0.03, float(self.emb.plate_radius_m()) - 0.003)
            except Exception:  # noqa: BLE001
                pass
        if hasattr(self.emb, "plate_rim_height_m"):
            try:
                rim_z = float(self.emb.plate_rim_height_m()) * 0.85
            except Exception:  # noqa: BLE001
                pass

        # Direction: prefer pixel_hint vs measured center in image → table plane via locate bias;
        # fallback toward robot base (negative Y in desk frame) for reachability.
        direction = np.array([0.0, -1.0])
        if pixel_hint is not None and len(pixel_hint) >= 2:
            try:
                calib = self.emb.camera_calibration("front")
                from desk_harness.perception.color_plane import unproject_to_plane

                img = self.emb.camera_image("front")
                h = int(img.shape[0]) if img is not None else 480
                w = int(img.shape[1]) if img is not None else 640
                tip = unproject_to_plane(
                    float(pixel_hint[0]),
                    float(pixel_hint[1]),
                    w,
                    h,
                    calib["pos"],
                    calib["mat"],
                    float(calib["fovy_deg"]),
                    plane_z=float(c[2]),
                )
                if tip is not None:
                    delta = np.asarray(tip[:2], dtype=float) - c[:2]
                    n = float(np.linalg.norm(delta))
                    if n > 1e-4:
                        direction = delta / n
            except Exception:  # noqa: BLE001
                direction = np.array([0.0, -1.0])

        # Prefer the rim point that stays inside workspace AABB.
        candidates = [
            direction,
            -direction,
            np.array([0.0, -1.0]),
            np.array([-1.0, 0.0]),
            np.array([1.0, 0.0]),
            np.array([0.0, 1.0]),
        ]
        best = None
        best_score = -1e9
        for d in candidates:
            dn = float(np.linalg.norm(d))
            if dn < 1e-6:
                continue
            d = d / dn
            p = c.copy()
            p[0] = float(c[0] + d[0] * radius)
            p[1] = float(c[1] + d[1] * radius)
            p[2] = float(rim_z)
            reach = self._assess_reachability(p)
            score = 10.0 if reach.get("reachable") else -10.0
            score += float(reach.get("workspace_margin_m", {}).get("y", 0.0))
            # Prefer toward base (smaller |y| toward 0 from +y plate).
            score -= abs(float(p[1]))
            if score > best_score:
                best_score = score
                best = (p, d, reach)
        assert best is not None
        p, d, reach = best
        return {
            "xyz": [float(x) for x in p],
            "center": [float(x) for x in c],
            "direction": [float(d[0]), float(d[1])],
            "radius_m": float(radius),
            "rim_z": float(rim_z),
            "reachability": reach,
            "query": query,
        }

    def _plate_was_lifted(self, before: np.ndarray | None) -> bool:
        if before is None or not hasattr(self.emb, "body_position"):
            return False
        try:
            after = np.asarray(self.emb.body_position("plate"), dtype=float)
        except Exception:  # noqa: BLE001
            return False
        dz = float(after[2] - before[2])
        dxy = float(np.linalg.norm(after[:2] - before[:2]))
        return dz > 0.008 or dxy > 0.015

    def _run_rim_pick(self, rim_xyz: np.ndarray, *, center_xy: np.ndarray) -> None:
        """Top-down pinch on plate rim: approach slightly outside, close on rim, lift."""
        if not self.enable_ik:
            raise RuntimeError("IK disabled")
        rim = np.asarray(rim_xyz, dtype=float).reshape(3)
        cxy = np.asarray(center_xy, dtype=float).reshape(2)
        radial = rim[:2] - cxy
        n = float(np.linalg.norm(radial))
        if n < 1e-6:
            radial = np.array([0.0, -1.0])
            n = 1.0
        radial = radial / n
        outside = rim.copy()
        outside[0] = float(rim[0] + radial[0] * 0.006)
        outside[1] = float(rim[1] + radial[1] * 0.006)
        outside[2] = float(rim[2] + 0.002)
        high = rim + np.array([0.0, 0.0, 0.08])
        high_out = outside + np.array([0.0, 0.0, 0.08])
        motions = [
            (high_out, 70, 1.2),
            (outside, 70, 1.0),
            (rim, 70, 0.7),
            (rim, 0, 1.1),  # dwell closed on rim
            (high, 0, 1.2),
        ]
        self._execute_motions(motions)

    def _run_pick_place(self, pick_xyz: np.ndarray, place_xyz: np.ndarray | None) -> None:
        if not self.enable_ik:
            raise RuntimeError("IK disabled")
        high = pick_xyz + np.array([0, 0, 0.075])
        motions = [
            (high, 70, 1.2),
            (pick_xyz, 70, 1.0),
            (pick_xyz, 0, 0.7),
            (high, 0, 1.0),
        ]
        if place_xyz is not None:
            high_place = place_xyz + np.array([0, 0, 0.075])
            motions.extend(
                [
                    (high_place, 0, 1.2),
                    (place_xyz, 0, 1.0),
                    (place_xyz, 70, 0.6),
                    (high_place, 70, 1.0),
                ]
            )
        self._execute_motions(motions)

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
        start = np.asarray(self.emb.get_obs()["agent_pos"], dtype=np.float32)
        for position, grip, seconds in motions:
            goal = self.emb.solve_ik(np.asarray(position, dtype=float), gripper=grip)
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
            start = goal.astype(np.float32)

    def _track(self, info: dict[str, Any], term: bool, trunc: bool) -> None:
        self.last_info = info or {}
        if info.get("is_success"):
            self.success = True
        if term:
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
