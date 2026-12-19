"""Harness capabilities below tools and skills.

These answer geometry and proprioception questions. They do not choose a task
strategy and they do not certify that an instruction succeeded.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from desk_harness.adapters.embodiment.base import Embodiment
from desk_harness.capabilities.contact import (
    classify_arm_contact,
    classify_gripper_close,
    detect_signal_jump,
    fit_empty_close_baseline,
    judge_grasp_contact,
)
from desk_harness.capabilities.extent import (
    extent_from_points,
    extent_from_stereo_pairs,
    footprint_from_pixels,
    pixels_from_box,
)
from desk_harness.perception.detect import Detector
from desk_harness.capabilities.geometry import (
    TABLE_Z,
    pixel_ray,
    triangulate_pixels,
    unproject_to_plane,
)
from desk_harness.capabilities.motion import diagnose_command


def _pose_dict(transform: np.ndarray | None, *, frame: str) -> dict[str, Any]:
    if transform is None:
        return {"ok": False, "reason": f"no_{frame}_pose", "frame": frame}
    T = np.asarray(transform, dtype=float).reshape(4, 4)
    return {
        "ok": True,
        "frame": frame,
        "xyz": [float(x) for x in T[:3, 3]],
        "rotation": [[float(x) for x in row] for row in T[:3, :3]],
        "transform": [[float(x) for x in row] for row in T],
    }


class HarnessCapabilities:
    """Pose, kinematics, 3D fixation, motion diagnosis, contact cues."""

    def __init__(
        self,
        embodiment: Embodiment,
        *,
        robot_cfg: dict[str, Any] | None = None,
        detector: Detector | None = None,
    ):
        self.emb = embodiment
        self.robot_cfg = dict(robot_cfg or {})
        self.detector = detector
        self._empty_close_deg: float | None = None
        self._empty_close_meta: dict[str, Any] | None = None
        self._load_baseline: list[float] = []
        self._current_baseline: list[float] = []
        raw_empty = self.robot_cfg.get("empty_close_deg")
        if raw_empty is not None:
            self.set_empty_close_baseline([float(raw_empty)])

    def joint_positions(self) -> dict[str, Any]:
        obs = self.emb.get_obs()
        joints = [float(x) for x in list(obs.get("agent_pos") or [])]
        return {"ok": bool(joints), "joints_deg": joints}

    def tcp_pose(self) -> dict[str, Any]:
        transform = None
        if hasattr(self.emb, "end_effector_transform"):
            try:
                transform = self.emb.end_effector_transform()
            except Exception:  # noqa: BLE001
                transform = None
        if transform is None and hasattr(self.emb, "end_effector_xyz"):
            try:
                xyz = self.emb.end_effector_xyz()
            except Exception:  # noqa: BLE001
                xyz = None
            if xyz is not None:
                T = np.eye(4)
                T[:3, 3] = np.asarray(xyz, dtype=float).reshape(3)
                out = _pose_dict(T, frame="tcp")
                out["rotation_known"] = False
                return out
        out = _pose_dict(None if transform is None else np.asarray(transform, dtype=float), frame="tcp")
        if out.get("ok"):
            out["rotation_known"] = True
        return out

    def camera_pose(self, name: str) -> dict[str, Any]:
        try:
            calib = self.emb.camera_calibration(name)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "reason": f"no_camera_calib:{exc}", "camera": name}
        pos = np.asarray(calib["pos"], dtype=float).reshape(3)
        mat = np.asarray(calib["mat"], dtype=float).reshape(3, 3)
        return {
            "ok": True,
            "camera": name,
            "xyz": [float(x) for x in pos],
            "rotation": [[float(x) for x in row] for row in mat],
            "fovy_deg": float(calib["fovy_deg"]),
            "mode": calib.get("mode"),
            "source": calib.get("source"),
        }

    def wrist_camera_pose(self) -> dict[str, Any]:
        return self.camera_pose("wrist")

    def forward_kinematics(self, joints_deg: list[float] | np.ndarray) -> dict[str, Any]:
        if not hasattr(self.emb, "forward_kinematics"):
            return {"ok": False, "reason": "fk_unavailable"}
        try:
            transform = self.emb.forward_kinematics(np.asarray(joints_deg, dtype=float))
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "reason": f"fk_failed:{exc}"}
        return _pose_dict(None if transform is None else np.asarray(transform, dtype=float), frame="tcp")

    def inverse_kinematics(
        self,
        xyz: list[float] | np.ndarray,
        *,
        gripper: float = 40.0,
    ) -> dict[str, Any]:
        target = np.asarray(xyz, dtype=float).reshape(3)
        try:
            joints = self.emb.solve_ik(target, gripper=float(gripper))
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "reason": "ik_unsolved", "error": str(exc), "xyz": [float(x) for x in target]}
        q = [float(x) for x in list(joints)[:6]]
        out: dict[str, Any] = {"ok": True, "joints_deg": q, "xyz": [float(x) for x in target]}
        fk = self.forward_kinematics(q)
        if fk.get("ok"):
            err = float(np.linalg.norm(np.asarray(fk["xyz"], dtype=float) - target))
            out["residual_m"] = err
            tol = float(self.robot_cfg.get("ik_error_max_m") or self.robot_cfg.get("ik_error_warn_m") or 0.025)
            if err > tol:
                out["ok"] = False
                out["reason"] = "ik_residual"
        return out

    def ray_from_pixel(
        self,
        camera: str,
        pixel_uv: list[float],
        image_wh: tuple[int, int],
    ) -> dict[str, Any]:
        pose = self.camera_pose(camera)
        if not pose.get("ok"):
            return pose
        origin, direction = pixel_ray(
            float(pixel_uv[0]),
            float(pixel_uv[1]),
            int(image_wh[0]),
            int(image_wh[1]),
            pose["xyz"],
            pose["rotation"],
            float(pose["fovy_deg"]),
        )
        return {
            "ok": True,
            "camera": camera,
            "origin": [float(x) for x in origin],
            "direction": [float(x) for x in direction],
        }

    def point_on_plane(
        self,
        camera: str,
        pixel_uv: list[float],
        image_wh: tuple[int, int],
        *,
        plane_z: float = TABLE_Z,
    ) -> dict[str, Any]:
        pose = self.camera_pose(camera)
        if not pose.get("ok"):
            return pose
        hit = unproject_to_plane(
            float(pixel_uv[0]),
            float(pixel_uv[1]),
            int(image_wh[0]),
            int(image_wh[1]),
            pose["xyz"],
            pose["rotation"],
            float(pose["fovy_deg"]),
            plane_z=plane_z,
        )
        if hit is None:
            return {"ok": False, "reason": "ray_misses_plane", "camera": camera}
        return {
            "ok": True,
            "camera": camera,
            "xyz": [float(x) for x in hit],
            "plane_z": float(plane_z),
            "assumption": "table_plane",
        }

    def fix_point_stereo(
        self,
        pixel_front: list[float],
        pixel_wrist: list[float],
        image_wh_front: tuple[int, int],
        image_wh_wrist: tuple[int, int],
    ) -> dict[str, Any]:
        """Corresponding pixels on front and wrist → XYZ, including height."""
        try:
            front = self.emb.camera_calibration("front")
            wrist = self.emb.camera_calibration("wrist")
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "reason": f"no_camera_calib:{exc}"}
        return triangulate_pixels(
            pixel_front,
            pixel_wrist,
            front,
            wrist,
            image_wh_front,
            image_wh_wrist,
        )

    def extent_from_points(self, points_xyz: list[list[float]]) -> dict[str, Any]:
        return extent_from_points(points_xyz)

    def extent_from_stereo(
        self,
        pixel_pairs: list[tuple[list[float], list[float]]],
        image_wh_front: tuple[int, int],
        image_wh_wrist: tuple[int, int],
    ) -> dict[str, Any]:
        try:
            front = self.emb.camera_calibration("front")
            wrist = self.emb.camera_calibration("wrist")
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "reason": f"no_camera_calib:{exc}"}
        return extent_from_stereo_pairs(pixel_pairs, front, wrist, image_wh_front, image_wh_wrist)

    def detect_objects(self, query: str, camera: str = "front") -> dict[str, Any]:
        """Open-vocabulary boxes and centers on one camera. The model does not click."""
        q = (query or "").strip()
        if not q:
            return {"ok": False, "reason": "empty_query", "camera": camera}
        if self.detector is None:
            return {"ok": False, "reason": "detector_unavailable", "camera": camera}
        img = self.emb.camera_image(camera)
        if img is None:
            return {"ok": False, "reason": "no_camera", "camera": camera}
        result = self.detector.detect(np.asarray(img), [q])
        if not result.get("ok"):
            out = dict(result)
            out["camera"] = camera
            out["query"] = q
            return out
        detections = []
        for det in result.get("detections") or []:
            detections.append(
                {
                    "class_name": det.get("class_name"),
                    "confidence": float(det.get("confidence") or 0.0),
                    "center_uv": [float(x) for x in det["center_uv"]],
                    "box_xywh": [float(x) for x in det["box_xywh"]],
                }
            )
        return {
            "ok": True,
            "query": q,
            "camera": camera,
            "image_wh": result.get("image_wh"),
            "model": result.get("model"),
            "source": "yolo_world",
            "detections": detections,
            "n": len(detections),
        }

    def _best_detection(
        self,
        query: str,
        camera: str,
        *,
        detection: dict[str, Any] | None = None,
        image_wh: list[int] | tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        if detection is not None and image_wh is not None:
            return {
                "ok": True,
                "query": query,
                "camera": camera,
                "image_wh": [int(image_wh[0]), int(image_wh[1])],
                "detection": detection,
            }
        found = self.detect_objects(query, camera=camera)
        if not found.get("ok"):
            return found
        dets = found.get("detections") or []
        if not dets:
            return {"ok": False, "reason": "not_detected", "query": query, "camera": camera}
        return {
            "ok": True,
            "query": query,
            "camera": camera,
            "image_wh": found.get("image_wh"),
            "detection": dets[0],
            "candidates": dets[:5],
        }

    def fix_object_stereo(
        self,
        query: str,
        *,
        front_detection: dict[str, Any] | None = None,
        front_image_wh: list[int] | tuple[int, int] | None = None,
        wrist_detection: dict[str, Any] | None = None,
        wrist_image_wh: list[int] | tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        """Detect the same query on front and wrist, then triangulate the centers.

        Height comes from the two rays. If the wrist view misses the object, or
        the rays disagree with the table-plane point, the caller should fall
        back to the single-camera plane.
        """
        front = self._best_detection(
            query,
            "front",
            detection=front_detection,
            image_wh=front_image_wh,
        )
        if not front.get("ok"):
            return {**front, "source": "stereo"}
        wrist = self._best_detection(
            query,
            "wrist",
            detection=wrist_detection,
            image_wh=wrist_image_wh,
        )
        if not wrist.get("ok"):
            return {
                "ok": False,
                "reason": wrist.get("reason") or "wrist_not_detected",
                "query": query,
                "front": front.get("detection"),
                "source": "stereo",
            }
        front_det = front["detection"]
        wrist_det = wrist["detection"]
        front_wh = front.get("image_wh") or [0, 0]
        wrist_wh = wrist.get("image_wh") or [0, 0]
        tri = self.fix_point_stereo(
            front_det["center_uv"],
            wrist_det["center_uv"],
            (int(front_wh[0]), int(front_wh[1])),
            (int(wrist_wh[0]), int(wrist_wh[1])),
        )
        if not tri.get("ok"):
            return {
                **tri,
                "query": query,
                "front_uv": front_det["center_uv"],
                "wrist_uv": wrist_det["center_uv"],
                "source": "stereo",
            }
        xyz = [float(x) for x in tri["xyz"]]
        if xyz[2] < -0.02 or xyz[2] > 0.20:
            return {
                "ok": False,
                "reason": "stereo_height_out_of_range",
                "query": query,
                "xyz": xyz,
                "source": "stereo",
            }
        plane = self.point_on_plane(
            "front",
            front_det["center_uv"],
            (int(front_wh[0]), int(front_wh[1])),
        )
        if plane.get("ok"):
            plane_xy = np.asarray(plane["xyz"][:2], dtype=float)
            stereo_xy = np.asarray(xyz[:2], dtype=float)
            if float(np.linalg.norm(stereo_xy - plane_xy)) > 0.08:
                return {
                    "ok": False,
                    "reason": "stereo_disagrees_with_plane",
                    "query": query,
                    "xyz": xyz,
                    "plane_xyz": plane.get("xyz"),
                    "source": "stereo",
                }
        return {
            "ok": True,
            "query": query,
            "xyz": xyz,
            "center_height_m": xyz[2],
            "front_uv": front_det["center_uv"],
            "wrist_uv": wrist_det["center_uv"],
            "front_box_xywh": front_det.get("box_xywh"),
            "wrist_box_xywh": wrist_det.get("box_xywh"),
            "front_confidence": front_det.get("confidence"),
            "wrist_confidence": wrist_det.get("confidence"),
            "plane_xyz": plane.get("xyz") if plane.get("ok") else None,
            "gap_m": tri.get("gap_m"),
            "angle_deg": tri.get("angle_deg"),
            "source": "yolo_world+stereo",
        }

    def find_center(self, query: str, camera: str = "front") -> dict[str, Any]:
        """Detect the object, take the box center, drop it onto the table plane."""
        found = self.detect_objects(query, camera=camera)
        if not found.get("ok"):
            return found
        dets = found.get("detections") or []
        if not dets:
            return {"ok": False, "reason": "not_detected", "query": query, "camera": camera}
        best = dets[0]
        image_wh = found.get("image_wh") or [0, 0]
        plane = self.point_on_plane(camera, best["center_uv"], (int(image_wh[0]), int(image_wh[1])))
        if not plane.get("ok"):
            return {**plane, "query": query, "detection": best}
        return {
            "ok": True,
            "query": query,
            "camera": camera,
            "center_uv": best["center_uv"],
            "box_xywh": best["box_xywh"],
            "confidence": best["confidence"],
            "xyz": plane["xyz"],
            "source": "yolo_world+plane",
            "candidates": dets[:5],
        }

    def measure_size(
        self,
        query: str,
        camera: str = "front",
        pixel_hint: list[float] | None = None,
        box_hint_xywh: list[float] | None = None,
    ) -> dict[str, Any]:
        """Detect the box, sample its border, and measure the table footprint.

        Planar length and width come from the front box on the table.
        Full object height stays unknown from one silhouette. When the wrist
        camera also sees the same query, the stereo center gives the object
        center height above the table.
        """
        found = self.detect_objects(query, camera=camera)
        if not found.get("ok"):
            return found
        dets = found.get("detections") or []
        if not dets:
            return {"ok": False, "reason": "not_detected", "query": query, "camera": camera}
        from desk_harness.perception.hint import choose_detection

        hinted = choose_detection(
            dets,
            pixel_hint=pixel_hint,
            box_hint_xywh=box_hint_xywh,
            image_wh=found.get("image_wh"),
        )
        if (pixel_hint or box_hint_xywh) and hinted is None:
            return {
                "ok": False,
                "reason": "hint_missed_detection",
                "query": query,
                "camera": camera,
                "candidates": dets[:5],
                "note": "No detected box is near pixel_hint. Locate with the same hint, or rephrase.",
            }
        best = hinted or dets[0]
        image_wh = found.get("image_wh") or [0, 0]
        size = self.footprint_from_pixels(
            camera,
            pixels_from_box(best["box_xywh"]),
            (int(image_wh[0]), int(image_wh[1])),
        )
        center = self.point_on_plane(camera, best["center_uv"], (int(image_wh[0]), int(image_wh[1])))
        if not size.get("ok"):
            return {**size, "query": query, "detection": best}
        stereo = {"ok": False, "reason": "stereo_skipped"}
        if camera == "front":
            stereo = self.fix_object_stereo(
                query,
                front_detection=best,
                front_image_wh=image_wh,
            )
        center_xyz = center.get("xyz") if center.get("ok") else None
        center_height_known = False
        center_height_m = None
        source = "yolo_world+plane"
        if stereo.get("ok"):
            center_xyz = stereo.get("xyz")
            center_height_m = stereo.get("center_height_m")
            center_height_known = True
            source = "yolo_world+stereo"
        return {
            "ok": True,
            "query": query,
            "camera": camera,
            "center_uv": best["center_uv"],
            "box_xywh": best["box_xywh"],
            "confidence": best["confidence"],
            "center_xyz": center_xyz,
            "length_m": size.get("length_m"),
            "width_m": size.get("width_m"),
            "height_m": None,
            "height_known": False,
            "center_height_m": center_height_m,
            "center_height_known": center_height_known,
            "size_xyz_m": size.get("size_xyz_m"),
            "assumption": "table_plane_box_footprint",
            "stereo": {
                "ok": bool(stereo.get("ok")),
                "reason": None if stereo.get("ok") else stereo.get("reason"),
                "xyz": stereo.get("xyz") if stereo.get("ok") else None,
            },
            "source": source,
            "candidates": dets[:5],
        }

    def footprint_from_pixels(
        self,
        camera: str,
        pixels_uv: list[list[float]],
        image_wh: tuple[int, int],
        *,
        plane_z: float = TABLE_Z,
    ) -> dict[str, Any]:
        try:
            calib = self.emb.camera_calibration(camera)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "reason": f"no_camera_calib:{exc}", "camera": camera}
        return footprint_from_pixels(pixels_uv, calib, image_wh, plane_z=plane_z)

    def set_empty_close_baseline(self, samples_deg: list[float]) -> dict[str, Any]:
        fitted = fit_empty_close_baseline(samples_deg)
        if fitted.get("ok"):
            self._empty_close_deg = float(fitted["empty_close_deg"])
            self._empty_close_meta = fitted
        return fitted

    def diagnose_last_command(self, **kwargs: Any) -> dict[str, Any]:
        trace = None
        if hasattr(self.emb, "last_command_trace"):
            try:
                trace = self.emb.last_command_trace()
            except Exception:  # noqa: BLE001
                trace = None
        if not trace:
            return {"ok": False, "reason": "no_command_trace"}
        payload = dict(trace)
        payload.update(kwargs)
        return diagnose_command(
            requested=payload["requested"],
            sent=payload["sent"],
            measured=payload["measured"],
            read_ok=bool(payload.get("read_ok", True)),
            joint_limit_clipped=bool(payload.get("joint_limit_clipped", False)),
            step_limit_clipped=bool(payload.get("step_limit_clipped", False)),
            latency_s=payload.get("latency_s"),
            latency_limit_s=float(payload.get("latency_limit_s", 0.25)),
            ik_ok=payload.get("ik_ok"),
            ik_error_m=payload.get("ik_error_m"),
            ik_tol_m=float(payload.get("ik_tol_m", 0.025)),
            track_tol_deg=float(payload.get("track_tol_deg", 3.0)),
        )

    def gripper_contact(self, *, command_deg: float, measured_deg: float | None = None) -> dict[str, Any]:
        if measured_deg is None:
            joints = self.joint_positions().get("joints_deg") or []
            if len(joints) < 6:
                return {"ok": False, "reason": "no_gripper_reading", "contact": False}
            measured_deg = float(joints[5])
        margin = float(self.robot_cfg.get("gripper_contact_margin_deg") or 4.0)
        return classify_gripper_close(
            command_deg=float(command_deg),
            measured_deg=float(measured_deg),
            baseline_empty_deg=self._empty_close_deg,
            margin_deg=margin,
        )

    def arm_contact(self, diagnosis: dict[str, Any] | None = None) -> dict[str, Any]:
        diag = diagnosis if diagnosis is not None else self.diagnose_last_command()
        if not diag.get("reason") and not diag.get("ok"):
            return {"ok": False, "contact": False, "reason": diag.get("reason") or "no_diagnosis"}
        return classify_arm_contact(diag)

    def read_drive_feedback(self, motor: str = "gripper") -> dict[str, Any]:
        if not hasattr(self.emb, "read_drive_feedback"):
            return {"ok": False, "reason": "drive_feedback_unavailable"}
        try:
            sample = self.emb.read_drive_feedback(motor)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "reason": f"drive_feedback_failed:{exc}"}
        if not sample:
            return {"ok": False, "reason": "drive_feedback_unavailable", "motor": motor}
        out = dict(sample)
        out["ok"] = True
        return out

    def set_drive_baseline(self, load_samples: list[float], current_samples: list[float]) -> dict[str, Any]:
        if not load_samples or not current_samples:
            return {"ok": False, "reason": "empty_drive_baseline"}
        self._load_baseline = [float(x) for x in load_samples]
        self._current_baseline = [float(x) for x in current_samples]
        return {
            "ok": True,
            "load_n": len(self._load_baseline),
            "current_n": len(self._current_baseline),
        }

    def judge_grasp(
        self,
        *,
        command_deg: float,
        measured_deg: float | None = None,
        load_samples: list[float] | None = None,
        current_samples: list[float] | None = None,
        diagnosis: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        gripper = self.gripper_contact(command_deg=command_deg, measured_deg=measured_deg)
        arm = None if diagnosis is None else self.arm_contact(diagnosis)
        load_floor = float(self.robot_cfg.get("load_jump_noise_floor") or 40.0)
        current_floor = float(self.robot_cfg.get("current_jump_noise_floor_ma") or 80.0)
        load_jump = detect_signal_jump(self._load_baseline, load_samples, noise_floor=load_floor)
        current_jump = detect_signal_jump(
            self._current_baseline,
            current_samples,
            noise_floor=current_floor,
        )
        return judge_grasp_contact(
            gripper_cue=gripper,
            load_jump=load_jump,
            current_jump=current_jump,
            arm_cue=arm,
        )
