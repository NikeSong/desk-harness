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
                    "Locate XYZ is the JAW/TCP target on the table (not the wrist camera). "
                    "Object is NOT grasped yet — call pick next. "
                    "If reachable=false, call done(reason='unreachable')."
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
        camera: str = "front",
    ) -> dict[str, Any]:
        cam_err = _reject_non_front_pick_camera(camera)
        if cam_err is not None:
            return cam_err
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
                "reason": "same_approach_blocked",
                "measured_xyz": target.get("xyz"),
                "pixel_hint": pixel_hint,
                "fail_streak": streak,
                "reachable": False,
                "source": target.get("source"),
                "note": (
                    "Refusing another empty grasp at the same pose (anti-loop). "
                    "Do NOT done the whole task. Change pixel_hint a lot, pick a different "
                    "object, or call plan(thought=...) to replan safer remaining targets."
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
                    "Do NOT retry the same pick, and do NOT done the whole arrangement. "
                    "Skip this object for now, finish closer ones, or plan() with nearer xy."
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
            low = msg.lower()
            if "approach_short" in low:
                reason = "approach_short"
                reachable_flag: bool | None = True
                note = (
                    f"Approach landed a few cm short ({msg}). NOT a hard workspace miss — "
                    "call plan(thought=...), then retry pick with a slightly closer pixel_hint "
                    "or look(closer). Do NOT done the whole task."
                )
            elif "unreachable" in low or ("ik" in low and "error" in low):
                reason = "unreachable"
                reachable_flag = False
                note = (
                    f"IK/motion failed ({msg}). Skip this object / replan closer — "
                    "do not done the whole task; do not retry the identical pose."
                )
            else:
                reason = f"pick_failed:{exc}"
                reachable_flag = True
                note = (
                    f"Pick motion raised an error ({msg}); inspect cameras, "
                    "then retry once with a new hint."
                )
            return {
                "ok": False,
                "grasped": False,
                "reason": reason,
                "reachable": reachable_flag,
                "reachability": reach,
                "measured_xyz": [float(x) for x in xyz],
                "grasp_mode": mode,
                "error": msg,
                "note": note,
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
        # Motion reached grasp (or raised); post-lift miss is not an approach failure.
        exec_miss = False
        approach_short = False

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
        near_limit = bool(reach.get("near_workspace_limit"))
        # Grasp waypoint was already verified before close; empty contact → grasp_failed.
        motion_ok = True
        if not reach.get("reachable") or exec_miss:
            reason = "unreachable"
        elif approach_short:
            reason = "approach_short"
        elif motion_ok and streak >= 1:
            reason = "grasp_failed"
        elif near_limit and streak >= 1 and exec_miss:
            reason = "unreachable"
        elif streak >= 2:
            reason = "give_up_grasp"
        else:
            reason = "grasp_failed"
        reachable_flag = (
            bool(reach.get("reachable"))
            and reason != "unreachable"
            and not exec_miss
        )
        fail_note = self._grasp_fail_note(
            reason, streak, post.get("xyz"), exec_miss or near_limit
        )
        if reason == "approach_short":
            fail_note = (
                f"Approach short by {ee_err_approach:.3f} m — workspace is likely OK. "
                "Retry with a fresh front pixel_hint (slightly toward base) or look(closer); "
                "do NOT treat as unreachable. "
            ) + fail_note
        if motion_ok and reason == "grasp_failed":
            fail_note = (
                "Arm reached the grasp pose and closed the jaws, but no contact was confirmed. "
                "LOOK at the WRIST image: if the object is in the jaws, call verify_task then done "
                "(pick-up). If empty, change pixel_hint and pick once more. "
            ) + fail_note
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
        # Never promote scene GT (place_red_in_plate etc.) into agent success.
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
        # place_at completion ≠ instruction success (no scene-GT shortcut).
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
        # No invented success: belief must come from verify / pick_up confirm, never from
        # scene YAML GT or "done without evidence".
        text = (reason or "").lower()
        failish = any(
            k in text
            for k in (
                "fail",
                "unreach",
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
            )
        )
        if failish:
            self.agent_believes_success = False
        # Free-form: require a prior geometric verify True — looking at cameras in prose is not enough.
        if self._instruction_kind() == "freeform" and self.agent_believes_success is not True:
            self.agent_believes_success = False
        return {
            "ok": True,
            "done": True,
            "reason": reason or "agent_done",
            "success": self.agent_believes_success is True,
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
        place_words = ("放在", "放到", "放入", "放进", "叠", "place", "stack", " on top", " into ", " in the plate")
        pick_words = ("拿起", "捏住", "抓起", "捡起", "举起", "pick up", "lift", "grasp", "pinch")
        has_place = any(w in raw or w in text for w in place_words)
        has_pick = any(w in raw or w in text for w in pick_words)
        if has_pick and not has_place:
            return "pick_up"
        if "stack" in text or " on top" in text or "叠" in raw or "上面" in raw:
            return "stack"
        if has_place:
            return "place"
        # Unknown / free-form — never degrade to place_red_in_plate semantics.
        return "freeform"

    def _cube_xy_samples(self) -> list[tuple[str, list[float]]]:
        """Measure cube XY via locate (fair perception) — never scene-task GT."""
        colors = ("red", "blue", "green", "yellow", "orange")
        names: list[str] = list(colors)
        if hasattr(self.emb, "object_names"):
            try:
                names = [n for n in self.emb.object_names() if n in colors] or list(colors)
            except Exception:  # noqa: BLE001
                names = list(colors)
        out: list[tuple[str, list[float]]] = []
        for name in names:
            loc = self.locate(name)
            if not loc.get("ok"):
                continue
            xyz = loc.get("xyz") or loc.get("xyz_base")
            if not xyz or len(xyz) < 2:
                continue
            out.append((name, [float(xyz[0]), float(xyz[1])]))
        return out

    @staticmethod
    def _xy_form_line(
        xys: list[list[float]],
        *,
        max_residual_m: float = 0.028,
        min_span_m: float = 0.07,
    ) -> tuple[bool, dict[str, Any]]:
        pts = np.asarray(xys, dtype=float)
        if pts.ndim != 2 or pts.shape[0] < 3:
            return False, {"n": int(pts.shape[0]) if pts.ndim == 2 else 0, "reason": "need_>=3_points"}
        mean = pts.mean(axis=0)
        centered = pts - mean
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        direction = vt[0]
        along = centered @ direction
        proj = along[:, None] * direction
        resid = np.linalg.norm(centered - proj, axis=1)
        max_r = float(resid.max())
        span = float(np.ptp(along))
        ok = max_r <= max_residual_m and span >= min_span_m
        return ok, {
            "n": int(pts.shape[0]),
            "max_residual_m": max_r,
            "span_m": span,
            "max_residual_limit_m": max_residual_m,
            "min_span_m": min_span_m,
        }

    @staticmethod
    def _xy_form_s(
        xys: list[list[float]],
        *,
        min_span_m: float = 0.07,
        min_ortho_span_m: float = 0.045,
        monotone_eps_m: float = 0.008,
    ) -> tuple[bool, dict[str, Any]]:
        """Heuristic S: enough span, not a straight line, ≥1 direction flip in the minor axis."""
        pts = np.asarray(xys, dtype=float)
        if pts.ndim != 2 or pts.shape[0] < 4:
            return False, {"n": int(pts.shape[0]) if pts.ndim == 2 else 0, "reason": "need_>=4_points"}
        span_x = float(np.ptp(pts[:, 0]))
        span_y = float(np.ptp(pts[:, 1]))
        if span_x >= span_y:
            order = np.argsort(pts[:, 0])
            ortho = pts[order, 1]
            along_span, ortho_span = span_x, span_y
            orientation = "horizontal_major"
        else:
            order = np.argsort(pts[:, 1])
            ortho = pts[order, 0]
            along_span, ortho_span = span_y, span_x
            orientation = "vertical_major"
        diffs = np.diff(ortho)
        signs = [int(np.sign(d)) for d in diffs if abs(float(d)) > monotone_eps_m]
        flips = 0
        for i in range(1, len(signs)):
            if signs[i] != 0 and signs[i - 1] != 0 and signs[i] != signs[i - 1]:
                flips += 1
        line_ok, line_m = SkillRuntime._xy_form_line(
            [list(map(float, p)) for p in pts],
            max_residual_m=0.022,
            min_span_m=0.05,
        )
        metrics = {
            "n": int(pts.shape[0]),
            "flips": flips,
            "span_along_m": along_span,
            "span_ortho_m": ortho_span,
            "orientation": orientation,
            "too_linear": bool(line_ok),
            "line_metrics": line_m,
            "min_span_m": min_span_m,
            "min_ortho_span_m": min_ortho_span_m,
        }
        if line_ok:
            return False, {**metrics, "reason": "too_linear_for_s"}
        ok = (
            flips >= 1
            and along_span >= min_span_m
            and ortho_span >= min_ortho_span_m
        )
        if not ok and flips < 1:
            metrics["reason"] = "no_s_curve_flip"
        elif not ok:
            metrics["reason"] = "span_too_small"
        return ok, metrics

    def _verify_freeform_layout(self) -> dict[str, Any]:
        """Score free-form layouts from measured cube distribution — never place_red_in_plate GT."""
        import re

        raw = self.task_hint or ""
        text = raw.lower()
        sish = bool(
            re.search(
                r"摆成\s*s|排成\s*s|做成\s*s|s\s*形|蛇形|letter\s*s|s-?shape",
                text,
            )
        )
        lineish = (not sish) and any(
            w in raw or w in text
            for w in ("一字", "一条线", "直线", "一排", "line", "row")
        )
        samples = self._cube_xy_samples()
        positions = {name: xy for name, xy in samples}

        if sish:
            if len(samples) < 4:
                self.agent_believes_success = False
                return {
                    "ok": True,
                    "success": False,
                    "kind": "freeform_s",
                    "reason": "need_at_least_4_cubes",
                    "positions": positions,
                    "holding": self.holding,
                    "note": (
                        "S layout requires ≥4 visible cubes with a curved polyline (not a straight "
                        "line). Keep arranging with place_at/push, then verify_task again."
                    ),
                    "source": "layout_geometry",
                }
            ok, metrics = self._xy_form_s([xy for _, xy in samples])
            self.agent_believes_success = bool(ok)
            return {
                "ok": True,
                "success": bool(ok),
                "kind": "freeform_s",
                "reason": None if ok else metrics.get("reason") or "cubes_not_s_shaped",
                "metrics": metrics,
                "positions": positions,
                "holding": self.holding,
                "note": (
                    None
                    if ok
                    else (
                        "Cubes do not form an S-like curve yet (need span + at least one bend; "
                        "a straight line fails). Adjust with place_at/push using your own coords, "
                        "then verify_task again — do not done yet."
                    )
                ),
                "source": "layout_geometry",
            }

        if lineish:
            if len(samples) < 3:
                self.agent_believes_success = False
                return {
                    "ok": True,
                    "success": False,
                    "kind": "freeform_line",
                    "reason": "need_at_least_3_cubes",
                    "positions": positions,
                    "holding": self.holding,
                    "note": (
                        "Line layout requires ≥3 visible cubes. Keep arranging with "
                        "place_at/push, then verify_task again."
                    ),
                    "source": "layout_geometry",
                }
            ok, metrics = self._xy_form_line([xy for _, xy in samples])
            self.agent_believes_success = bool(ok)
            return {
                "ok": True,
                "success": bool(ok),
                "kind": "freeform_line",
                "reason": None if ok else "cubes_not_in_line",
                "metrics": metrics,
                "positions": positions,
                "holding": self.holding,
                "note": (
                    None
                    if ok
                    else (
                        "Cubes are not in a straight line (residual too large or span too short). "
                        "Adjust with place_at/push, then verify_task again — do not done yet."
                    )
                ),
                "source": "layout_geometry",
            }

        # Unknown freeform shape: refuse to invent success.
        self.agent_believes_success = False
        return {
            "ok": True,
            "success": False,
            "kind": "freeform",
            "reason": "freeform_unscored",
            "positions": positions,
            "holding": self.holding,
            "note": (
                "No geometric scorer for this layout wording. Continue arranging from cameras; "
                "done will not count as success without a matching layout check."
            ),
            "source": "freeform_verify",
        }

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
            return self._verify_freeform_layout()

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
        # Camera/geometry only — never OR-in scene YAML is_success (place_red_in_plate etc.).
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
        # Explicit place-into-plate only when the instruction names the plate.
        if found and ("plate" in text or "盘" in raw):
            return found[0], "plate"
        if found and len(found) >= 2:
            return found[0], found[1]
        # No silent red→plate: leave unresolved for freeform / verify_not_seen.
        if found:
            return found[0], "unknown_destination"
        if self.holding:
            return self.holding, "unknown_destination"
        return "object", "unknown_destination"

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
                "look(closer) or change FRONT pixel_hint toward the base, then pick again."
            )
        if reason == "unreachable" or exec_miss:
            return (
                "Arm did not achieve a secure grasp — treat as UNREACHABLE / out of envelope. "
                "Do not keep picking the same spot. Skip this object or plan() closer targets; "
                "do NOT done the whole multi-step task yet."
            )
        if reason == "give_up_grasp" or streak >= 2:
            return (
                f"Empty grasp #{streak} at this approach. Stop repeating the same pose. "
                "Skip this object for now, pick another, or call plan(thought=...) to replan. "
                "Do NOT done the whole arrangement because of one cube."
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
        cfg = self.robot_cfg.get("wrist_cam_clearance_m") or {}
        approach_z = float(cfg.get("approach_z", 0.13))
        lead_x = float(cfg.get("lead_x", -0.015))
        nudge_x = float(cfg.get("grasp_nudge_x", 0.0))
        approach = p + np.array([lead_x, 0.0, approach_z])
        grasp_p = p + np.array([nudge_x, 0.0, 0.0])
        ik_grasp = self._probe_ik(grasp_p)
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

    def _pick_clearance_waypoints(self, pick_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Approach from above/base so Seeed wrist cam (above+outboard of TCP) clears.

        Final grasp XYZ is the jaw tip (TCP) on the object (+ optional grasp_nudge_x),
        not the wrist camera.
        """
        cfg = self.robot_cfg.get("wrist_cam_clearance_m") or {}
        approach_z = float(cfg.get("approach_z", 0.13))
        # Lead from base (−x) so jaws arrive before the outboard camera housing.
        lead_x = float(cfg.get("lead_x", -0.015))
        lead_y = float(cfg.get("lead_y", 0.0))
        nudge_x = float(cfg.get("grasp_nudge_x", 0.0))
        high = np.asarray(pick_xyz, dtype=float).copy()
        high[0] += lead_x
        high[1] += lead_y
        high[2] = float(pick_xyz[2]) + approach_z
        grasp = np.asarray(pick_xyz, dtype=float).copy()
        grasp[0] += nudge_x
        return high, grasp

    def _run_pick_place(self, pick_xyz: np.ndarray, place_xyz: np.ndarray | None) -> None:
        if not self.enable_ik:
            raise RuntimeError("IK disabled")
        # High approach with base-side lead: camera stays clear, TCP descends onto object.
        high, grasp = self._pick_clearance_waypoints(pick_xyz)
        # Descend open, verify TCP at grasp, THEN close — do not trust post-lift high error.
        self._execute_motions(
            [
                (high, 70, 5.0),
                (grasp, 70, 5.5),
            ]
        )
        # One extra push if still a couple cm short (common on this desk).
        try:
            self._require_ee_near(grasp, tol_m=0.016, label="grasp")
        except RuntimeError:
            self._execute_motions([(grasp, 70, 3.0)])
            self._require_ee_near(grasp, tol_m=0.02, label="grasp_retry")
        self._execute_motions(
            [
                (grasp, 5, 2.8),  # close jaws fully (per-tick step limit needs time)
                (high, 5, 2.5),
            ]
        )
        if place_xyz is not None:
            high_place = place_xyz + np.array([0, 0, 0.075])
            self._execute_motions(
                [
                    (high_place, 0, 1.2),
                    (place_xyz, 0, 1.0),
                    (place_xyz, 70, 0.6),
                    (high_place, 70, 1.0),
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
            "Do NOT pass wrist/raised. Re-call locate(camera='front', pixel_hint=...) then pick."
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
            f"Rejected: {via}={declared!r}. Grasp XYZ must use FRONT camera pixels, "
            "never wrist/raised. Wrist is for grasp confirmation only. "
            "Call locate(camera='front', pixel_hint=[u,v] on the FRONT image), then pick "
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
