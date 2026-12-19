import numpy as np

from desk_harness.adapters.embodiment.mock import MockEmbodiment
from desk_harness.capabilities.api import HarnessCapabilities
from desk_harness.skills.runtime import SkillRuntime


class _StereoEmbodiment(MockEmbodiment):
    def camera_calibration(self, name: str) -> dict:
        if name == "wrist":
            return {
                "name": "wrist",
                "pos": np.array([0.18, 0.05, 0.16]),
                "mat": np.array(
                    [
                        [0.0, -1.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0],
                    ]
                ),
                "fovy_deg": 60.0,
            }
        return {
            "name": "front",
            "pos": np.array([0.45, 0.0, 0.35]),
            "mat": np.array(
                [
                    [0.0, -0.8660254038, 0.5],
                    [1.0, 0.0, 0.0],
                    [0.0, 0.5, 0.8660254038],
                ]
            ),
            "fovy_deg": 45.0,
        }


class _PairDetector:
    def __init__(self, front_uv, wrist_uv):
        self.front_uv = front_uv
        self.wrist_uv = wrist_uv

    def detect(self, image, prompts):
        del prompts
        # Wrist frames in this test are tagged by a non-zero red channel.
        wrist = bool(np.asarray(image)[..., 0].mean() > 1.0)
        uv = self.wrist_uv if wrist else self.front_uv
        return {
            "ok": True,
            "model": "v2-s",
            "image_wh": [int(image.shape[1]), int(image.shape[0])],
            "detections": [
                {
                    "class_name": "cup",
                    "confidence": 0.9,
                    "center_uv": [float(uv[0]), float(uv[1])],
                    "box_xywh": [float(uv[0]) - 8.0, float(uv[1]) - 6.0, 16.0, 12.0],
                }
            ],
        }


def test_dispatch_records_count_and_time():
    skills = SkillRuntime(MockEmbodiment(), measure_backend="hybrid")
    first = skills.dispatch("observe_desk", {})
    second = skills.dispatch("plan", {"thought": "look then locate"})
    assert first["call"]["name"] == "observe_desk"
    assert first["call"]["index"] == 1
    assert first["call"]["duration_s"] >= 0.0
    assert first["call"]["started_at"] > 0
    assert second["call"]["index"] == 1
    usage = second["call"]
    snap = skills.tool_usage_snapshot()
    assert snap["total_calls"] == 2
    assert snap["by_tool"]["observe_desk"]["count"] == 1
    assert snap["by_tool"]["plan"]["count"] == 1
    assert snap["by_tool"]["observe_desk"]["last_called_at_iso"]
    observed = skills.dispatch("observe_desk", {})
    assert observed["tool_usage"]["by_tool"]["observe_desk"]["count"] == 2
    assert usage["started_at_iso"]


def test_motion_failure_notes_separate_ik_comm_and_other():
    skills = SkillRuntime(MockEmbodiment(), measure_backend="hybrid")
    skills.capabilities.diagnose_last_command = lambda **kwargs: {  # type: ignore[method-assign]
        "ok": False,
        "reason": "comm_fault",
    }
    comm = skills._classify_motion_failure(RuntimeError("bus timeout"), tool="pick")
    assert comm["reason"] == "comm_fault"
    assert "Communication failed" in comm["note"]
    assert "inverse-kinematics" in comm["note"]

    skills.capabilities.diagnose_last_command = lambda **kwargs: {  # type: ignore[method-assign]
        "ok": True,
        "reason": "reached",
    }
    ik = skills._classify_motion_failure(
        RuntimeError("IK target [0.4, 0.0, 0.01] is unreachable (error 0.120 m)"),
        tool="pick",
    )
    residual = skills._classify_motion_failure(
        RuntimeError("IK target [0.2, 0.0, 0.01] is unreachable (error 0.040 m)"),
        tool="pick",
    )
    other = skills._classify_motion_failure(RuntimeError("camera frame dropped"), tool="pick")
    assert ik["reason"] == "ik_unsolved"
    assert "no joint solution" in ik["note"]
    assert residual["reason"] == "ik_residual"
    assert "forward kinematics" in residual["note"]
    assert other["reason"] == "pick_failed"
    assert "other than inverse kinematics or communication" in other["note"]
    assert len({comm["note"], ik["note"], other["note"]}) == 3


def test_pick_reports_empty_grasp_when_contact_cue_is_negative(monkeypatch):
    skills = SkillRuntime(
        MockEmbodiment(),
        measure_backend="hybrid",
        robot_cfg={"empty_close_deg": 4.0},
    )
    monkeypatch.setattr(
        skills,
        "_resolve_xyz",
        lambda query, **kwargs: {
            "ok": True,
            "xyz": [0.2, 0.0, 0.012],
            "center_xyz": [0.2, 0.0, 0.03],
            "size": {"length_m": 0.04, "width_m": 0.03, "height_known": False},
            "confidence": 0.9,
            "source": "mock",
        },
    )
    monkeypatch.setattr(skills, "_assess_reachability", lambda xyz: {"reachable": True, "ik_grasp": {"ok": True}})
    monkeypatch.setattr(skills, "_run_pick_place", lambda **kwargs: None)
    monkeypatch.setattr(
        skills,
        "locate",
        lambda *args, **kwargs: {"ok": True, "xyz": [0.2, 0.0, 0.012]},
    )
    skills.emb._pos[5] = 4.5
    out = skills.pick("cup")
    assert out["ok"] is False
    assert out["reason"] == "grasp_empty"
    assert out["grasped"] is False
    assert "contact cue" in out["note"]
    assert out["size"]["length_m"] == 0.04
    assert out["center_xyz"] == [0.2, 0.0, 0.03]


def test_stereo_center_used_when_both_cameras_see_the_object():
    from desk_harness.capabilities.geometry import pixel_ray

    target = np.array([0.22, 0.02, 0.05])
    emb = _StereoEmbodiment()
    front = emb.camera_calibration("front")
    wrist = emb.camera_calibration("wrist")

    def _project(calib, xyz, wh=(64, 64)):
        # Inverse of the pinhole model is unnecessary: search the pixel whose ray
        # passes closest to the known point. The test only needs a consistent pair.
        best = None
        best_gap = 1e9
        for v in range(wh[1]):
            for u in range(wh[0]):
                origin, direction = pixel_ray(
                    float(u),
                    float(v),
                    wh[0],
                    wh[1],
                    calib["pos"],
                    calib["mat"],
                    float(calib["fovy_deg"]),
                )
                gap = float(np.linalg.norm(np.cross(xyz - origin, direction)))
                if gap < best_gap:
                    best_gap = gap
                    best = (float(u), float(v))
        return best

    front_uv = _project(front, target)
    wrist_uv = _project(wrist, target)
    detector = _PairDetector(front_uv, wrist_uv)
    caps = HarnessCapabilities(emb, detector=detector)
    # Tag the wrist image so the fake detector can tell the cameras apart.
    original = emb.camera_image

    def _image(name: str):
        img = original(name)
        if name == "wrist" and img is not None:
            img = np.asarray(img).copy()
            img[..., 0] = 40
        return img

    emb.camera_image = _image  # type: ignore[method-assign]
    hit = caps.fix_object_stereo("cup")
    assert hit["ok"] is True
    xyz = np.asarray(hit["xyz"], dtype=float)
    assert abs(float(xyz[2]) - 0.05) < 0.02
    assert float(np.linalg.norm(xyz[:2] - target[:2])) < 0.03
