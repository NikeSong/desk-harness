"""Locate and size skills. Detection owns the box; geometry owns the coordinates."""

from __future__ import annotations

from typing import Any

import numpy as np

from desk_harness.perception.measure import locate_object
from desk_harness.skills.notes import GRASP_Z_MAX_M as _GRASP_Z_MAX_M
from desk_harness.skills.notes import GRASP_Z_MIN_M as _GRASP_Z_MIN_M


class LocateOps:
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
            wrist_future = self._start_wrist_detect(q) if camera == "front" else None
            result = self._locate_grounded(
                q,
                camera=camera,
                pixel_hint=pixel_hint,
                box_hint_xywh=box_hint_xywh,
            )
            if result.get("ok"):
                wrist_hit = self._finish_wrist_detect(wrist_future)
                result = self._enrich_locate(result, q, camera=camera, wrist_hit=wrist_hit)
            elif wrist_future is not None:
                wrist_future.cancel()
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
            with self._state_lock:
                self.memory[key] = result
                self.memory["last"] = result
        return result

    def measure_size(
        self,
        query: str,
        camera: str = "front",
        pixel_hint: list[float] | None = None,
        box_hint_xywh: list[float] | None = None,
    ) -> dict[str, Any]:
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
        sized = self.capabilities.measure_size(
            query,
            camera=camera,
            pixel_hint=pixel_hint,
            box_hint_xywh=box_hint_xywh,
        )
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

    def _start_wrist_detect(self, query: str):
        detector = self.capabilities.detector
        if detector is None:
            return None
        image = self.emb.camera_image("wrist")
        if image is None:
            return None
        from concurrent.futures import ThreadPoolExecutor

        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(detector.detect, np.asarray(image).copy(), [query])
        future._desk_pool = pool  # type: ignore[attr-defined]
        return future

    def _finish_wrist_detect(self, future) -> dict[str, Any] | None:
        if future is None:
            return None
        pool = getattr(future, "_desk_pool", None)
        try:
            result = future.result(timeout=float(self.perception_cfg.get("yolo_world", {}).get("timeout_s") or 30))
        except Exception:
            result = None
        finally:
            if pool is not None:
                pool.shutdown(wait=False)
        if not isinstance(result, dict) or not result.get("ok"):
            return None
        dets = result.get("detections") or []
        if not dets:
            return None
        best = dets[0]
        return {
            "detection": {
                "center_uv": [float(v) for v in best["center_uv"]],
                "box_xywh": [float(v) for v in best["box_xywh"]],
                "confidence": best.get("confidence"),
                "class_name": best.get("class_name"),
            },
            "image_wh": result.get("image_wh"),
        }

    def _enrich_locate(
        self,
        result: dict[str, Any],
        query: str,
        *,
        camera: str,
        wrist_hit: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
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
        wrist_det = None if wrist_hit is None else wrist_hit.get("detection")
        wrist_wh = None if wrist_hit is None else wrist_hit.get("image_wh")
        stereo = self.capabilities.fix_object_stereo(
            query,
            front_detection=front_det,
            front_image_wh=image_wh,
            wrist_detection=wrist_det,
            wrist_image_wh=wrist_wh,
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

    def _locate_grounded(
        self,
        query: str,
        *,
        camera: str,
        pixel_hint: list[float] | None = None,
        box_hint_xywh: list[float] | None = None,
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
        pixel_hint: list[float] | None = None,
        box_hint_xywh: list[float] | None = None,
    ) -> dict[str, Any]:
        q = query.strip()
        if self.measure_backend != "privileged":
            located = self.locate(q, pixel_hint=pixel_hint, box_hint_xywh=box_hint_xywh)
        elif q.lower() in self.memory and self.memory[q.lower()].get("ok"):
            located = dict(self.memory[q.lower()])
        else:
            located = self.locate(q, pixel_hint=pixel_hint, box_hint_xywh=box_hint_xywh)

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
        with self._state_lock:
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

    def _plane_xyz_from_uv(self, uv: list[float], image_wh: tuple[int, int]) -> np.ndarray | None:
        try:
            calib = self.emb.camera_calibration("front")
        except Exception:
            return None
        from desk_harness.capabilities.geometry import unproject_to_plane

        hit = unproject_to_plane(
            float(uv[0]),
            float(uv[1]),
            int(image_wh[0]),
            int(image_wh[1]),
            calib["pos"],
            calib["mat"],
            float(calib["fovy_deg"]),
            plane_z=float(self.perception_cfg.get("table_z") or 0.0),
        )
        if hit is None:
            return None
        xyz = np.asarray(hit, dtype=float).reshape(3)
        bias = self.robot_cfg.get("measure_xy_bias_m")
        if bias and self.measure_backend != "privileged":
            xyz[0] += float(bias[0])
            xyz[1] += float(bias[1])
        return xyz

