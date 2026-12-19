"""Pick, place, push, and look. Motion failures stay distinct from an empty grasp."""

from __future__ import annotations

from typing import Any

import numpy as np

from desk_harness.skills.guards import (
    reject_non_front_pick_camera as _reject_non_front_pick_camera,
)
from desk_harness.skills.notes import MOTION_NOTES as _MOTION_NOTES


class ActionOps:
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
        cam_err = _reject_non_front_pick_camera(camera)
        if cam_err is not None:
            return cam_err
        self._last_close_gripper_deg = None
        self._last_gripper_plateau_deg = None
        target = self._resolve_xyz(query, pixel_hint=pixel_hint, box_hint_xywh=box_hint_xywh)
        if not target.get("ok"):
            if target.get("reason") == "not_grounded":
                return self._note_not_grounded(query)
            return target
        if (
            pixel_hint is None
            and float(target.get("confidence") or 0) < float(self.perception_cfg.get("reacquire_confidence", 0.08))
        ):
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

        self._ensure_empty_close_baseline()
        try:
            self._run_pick_place(
                pick_xyz=xyz,
                place_xyz=None,
                query=query,
                seed=target,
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
        # Post-grasp locate runs during retreat inside _run_pick_place when tracking is on.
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
        # A finger brush is not a grasp. Empty jaws that reached the close stop
        # stay empty even if the arm touched the object on the way down.
        cue_empty = (
            grasp_check.get("ok") is True
            and grasp_check.get("contact") is False
            and grasp_check.get("reason")
            in {"no_grasp_cue", "aperture_without_drive_jump", "drive_jump_without_aperture", "empty_close"}
        )
        contact_hit = (not cue_empty) and bool(sim_contact or grasp_check.get("contact") is True)
        contact_miss = cue_empty or (
            (not sim_contact)
            and grasp_check.get("ok") is True
            and grasp_check.get("contact") is False
            and grasp_check.get("reason")
            in {"no_grasp_cue", "aperture_without_drive_jump", "drive_jump_without_aperture"}
        )

        self.memory.pop(key, None)
        self.memory.pop("last", None)
        post = self._post_pick_measure or self.locate(query, pixel_hint=None, box_hint_xywh=None)
        self._post_pick_measure = None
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
            query,
            place=True,
            pixel_hint=pixel_hint,
            box_hint_xywh=box_hint_xywh,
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
            query,
            place=False,
            pixel_hint=pixel_hint,
            box_hint_xywh=box_hint_xywh,
        )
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
        if name == "open_gripper":
            # Opening the jaws drops whatever the software claimed to hold.
            self.holding = None
            out["holding"] = None
            out["note"] = "Gripper opened. Any held object is released. holding is now empty."
        if name == "close_gripper":
            try:
                measured = float(self.emb.get_obs()["agent_pos"][5])
            except Exception:  # noqa: BLE001
                measured = None
            out["grasp_check"] = self._judge_pick_contact(measured)
        if fault is not None:
            return {**out, **fault, "gesture": name}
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

    def _remeasure_grasp(
        self,
        query: str,
        seed: dict[str, Any] | None,
        grasp: np.ndarray,
    ) -> np.ndarray:
        """Refresh the grasp XY from the same instance. Disagreeing detections are ignored."""
        hint = None
        if seed:
            raw = seed.get("center_uv") or seed.get("pixel_uv")
            if isinstance(raw, (list, tuple)) and len(raw) >= 2:
                hint = [float(raw[0]), float(raw[1])]
        fresh = self.locate(query, camera="front", pixel_hint=hint)
        if not fresh.get("ok"):
            return grasp
        # After the arm is over the object, the old FRONT pixel can land on the jaws.
        # A hint-only remeasure is not a new detection; keep the pose already approached.
        if "pixel_hint" in str(fresh.get("source") or ""):
            return grasp
        new_xyz = np.asarray(fresh.get("xyz") or fresh.get("xyz_base"), dtype=float).reshape(3)
        jump = float(np.linalg.norm(new_xyz[:2] - grasp[:2]))
        if jump > 0.04:
            return grasp
        updated = grasp.copy()
        updated[0] = float(new_xyz[0])
        updated[1] = float(new_xyz[1])
        return updated

    def _run_pick_place(
        self,
        pick_xyz: np.ndarray,
        place_xyz: np.ndarray | None,
        *,
        query: str | None = None,
        seed: dict[str, Any] | None = None,
    ) -> None:
        if not self.enable_ik:
            raise RuntimeError("IK disabled")
        # High approach with base-side lead: camera stays clear, TCP descends onto object.
        high, grasp = self._pick_clearance_waypoints(pick_xyz)
        mid = grasp.copy()
        mid[2] = float(grasp[2]) + 0.035
        track = self._start_pick_track(query, seed) if query else None
        # Probe IK first — skip waypoints that cannot solve (avoid burning 3–5s each).
        cand_seqs: list[list[tuple[np.ndarray, float, float]]] = []
        if bool(self._probe_ik(high).get("ok")):
            cand_seqs.append([(high, 70, 2.2), (grasp, 70, 3.2)])
        if bool(self._probe_ik(mid).get("ok")):
            cand_seqs.append([(mid, 70, 2.0), (grasp, 70, 3.2)])
        cand_seqs.append([(grasp, 70, 3.5)])
        approached = False
        last_approach_exc: Exception | None = None
        try:
            for seq in cand_seqs:
                try:
                    grasp = self._execute_tracked_motions(seq, track, grasp)
                    approached = True
                    break
                except RuntimeError as exc:
                    if "target_lost" in str(exc):
                        raise
                    last_approach_exc = exc
                    continue
            if not approached and last_approach_exc is not None:
                try:
                    grasp = self._execute_tracked_motions([(grasp, 70, 4.0)], track, grasp)
                    approached = True
                except RuntimeError as exc:
                    if "target_lost" in str(exc):
                        raise
                    last_approach_exc = exc

            # Soft verify — do not raise past this point before jaw close.
            try:
                self._require_ee_near(grasp, tol_m=0.025, label="grasp")
            except RuntimeError:
                try:
                    grasp = self._execute_tracked_motions([(grasp, 70, 2.0)], track, grasp)
                except RuntimeError as exc:
                    if "target_lost" in str(exc):
                        raise

            # Final correction from the live box. A remeasure of a different object is ignored.
            if query and self.measure_backend != "privileged":
                if track is not None:
                    grasp = self._track_grasp_xy(track, grasp)
                    if not track.snapshot().get("ok"):
                        grasp = self._remeasure_grasp(query, seed, grasp)
                else:
                    grasp = self._remeasure_grasp(query, seed, grasp)
                mid = grasp.copy()
                mid[2] = float(grasp[2]) + 0.035
                high, _ = self._pick_clearance_waypoints(grasp)
        finally:
            if track is not None:
                track.close()

        # Baseline while jaws are still open. Reach the grasp first, then squeeze.
        self._sample_drive_baseline()
        try:
            self._execute_motions([(grasp, 70.0, 1.6)])
        except RuntimeError:
            pass
        self._last_close_gripper_deg = float(self._close_jaws_in_place(seconds=2.2, grip=0.0))

        # Retreat first. Sim cameras are not safe to read from another thread.
        try:
            self._execute_motions([(mid, 0.0, 1.6)])
        except RuntimeError:
            try:
                self._execute_motions([(high, 0.0, 1.6)])
            except RuntimeError:
                pass
        # Brief re-sample after retreat, overlapped with the post-grasp locate on the real arm.
        post_future = None
        post_pool = None
        if (
            query
            and self.measure_backend != "privileged"
            and getattr(self.emb, "name", "") == "so101_real"
        ):
            from concurrent.futures import ThreadPoolExecutor

            post_pool = ThreadPoolExecutor(max_workers=1)
            post_future = post_pool.submit(self.locate, query)
        self._last_close_gripper_deg = float(self._close_jaws_in_place(seconds=0.45, grip=0.0))
        if post_future is not None:
            try:
                self._post_pick_measure = post_future.result(timeout=30)
            except Exception:
                self._post_pick_measure = None
            if post_pool is not None:
                post_pool.shutdown(wait=False)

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

