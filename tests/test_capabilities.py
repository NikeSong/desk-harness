import numpy as np

from desk_harness.adapters.embodiment.mock import MockEmbodiment
from desk_harness.capabilities.api import HarnessCapabilities
from desk_harness.capabilities.contact import (
    classify_arm_contact,
    classify_gripper_close,
    detect_signal_jump,
    judge_grasp_contact,
)
from desk_harness.capabilities.extent import extent_from_points
from desk_harness.capabilities.geometry import pixel_ray, triangulate_rays, unproject_to_plane
from desk_harness.capabilities.motion import diagnose_command
from desk_harness.skills.runtime import SkillRuntime


_FRONT_POS = np.array([0.45, 0.0, 0.35])
_FRONT_MAT = np.array(
    [
        [0.0, -0.8660254038, 0.5],
        [1.0, 0.0, 0.0],
        [0.0, 0.5, 0.8660254038],
    ]
)


def test_front_center_ray_hits_known_table_point():
    hit = unproject_to_plane(319.5, 179.5, 640, 360, _FRONT_POS, _FRONT_MAT, 45.0)
    assert hit is not None
    assert abs(float(hit[0]) - 0.2479) < 1e-3
    assert abs(float(hit[1])) < 1e-3
    assert abs(float(hit[2])) < 1e-6


def test_stereo_rays_recover_height_above_table():
    target = np.array([0.22, 0.03, 0.06])
    origin_a = np.array([0.45, 0.0, 0.35])
    origin_b = np.array([0.18, 0.04, 0.16])
    dir_a = target - origin_a
    dir_b = target - origin_b
    out = triangulate_rays(origin_a, dir_a, origin_b, dir_b)
    assert out["ok"] is True
    xyz = np.asarray(out["xyz"], dtype=float)
    assert np.linalg.norm(xyz - target) < 1e-6
    assert xyz[2] > 0.04


def test_parallel_rays_are_rejected():
    out = triangulate_rays(
        np.array([0.0, 0.0, 0.3]),
        np.array([1.0, 0.0, -1.0]),
        np.array([0.0, 0.05, 0.3]),
        np.array([1.0, 0.0, -1.0]),
    )
    assert out["ok"] is False
    assert out["reason"] == "rays_nearly_parallel"


def test_pixel_ray_points_down_at_image_center():
    _origin, direction = pixel_ray(319.5, 179.5, 640, 360, _FRONT_POS, _FRONT_MAT, 45.0)
    assert direction[2] < 0
    assert abs(float(direction[1])) < 1e-6


def test_motion_diagnosis_prefers_control_faults_over_stall():
    requested = [0, 0, 0, 0, 0, 40]
    measured = [0, 0, 0, 0, 0, 40]
    assert diagnose_command(requested=requested, sent=requested, measured=measured, read_ok=False)["reason"] == "comm_fault"
    assert diagnose_command(requested=requested, sent=requested, measured=measured, ik_ok=False)["reason"] == "ik_unsolved"
    assert (
        diagnose_command(
            requested=requested,
            sent=[0, 0, 0, 0, 0, 40],
            measured=measured,
            joint_limit_clipped=True,
        )["reason"]
        == "joint_limit"
    )
    stalled = diagnose_command(
        requested=[10, 0, 0, 0, 0, 40],
        sent=[10, 0, 0, 0, 0, 40],
        measured=[0, 0, 0, 0, 0, 40],
    )
    assert stalled["reason"] == "tracking_stall"
    assert stalled["tracking_stall"] is True
    assert classify_arm_contact(stalled)["contact"] is True
    limited = diagnose_command(
        requested=[20, 0, 0, 0, 0, 40],
        sent=[10, 0, 0, 0, 0, 40],
        measured=[0, 0, 0, 0, 0, 40],
        step_limit_clipped=True,
    )
    assert classify_arm_contact(limited)["contact"] is False
    assert classify_arm_contact(limited)["reason"] == "control_fault"


def test_gripper_contact_uses_measured_empty_close():
    blocked = classify_gripper_close(
        command_deg=0.0,
        measured_deg=18.0,
        baseline_empty_deg=4.0,
        margin_deg=4.0,
    )
    empty = classify_gripper_close(
        command_deg=0.0,
        measured_deg=5.0,
        baseline_empty_deg=4.0,
        margin_deg=4.0,
    )
    missing = classify_gripper_close(command_deg=0.0, measured_deg=18.0, baseline_empty_deg=None)
    assert blocked["contact"] is True
    assert empty["contact"] is False
    assert missing["reason"] == "baseline_missing"


def test_capabilities_attach_below_skills_without_new_tools():
    skills = SkillRuntime(MockEmbodiment(), measure_backend="hybrid")
    assert isinstance(skills.capabilities, HarnessCapabilities)
    skills.emb.step(skills.emb.home_action())
    diag = skills.capabilities.diagnose_last_command()
    assert diag["reason"] == "reached"
    base = skills.capabilities.set_empty_close_baseline([3.5, 4.0, 4.5])
    assert base["ok"] is True
    cue = skills.capabilities.gripper_contact(command_deg=0.0, measured_deg=20.0)
    assert cue["contact"] is True


def test_extent_from_points_recovers_box_size():
    corners = [
        [0.10, -0.02, 0.00],
        [0.16, -0.02, 0.00],
        [0.10, 0.02, 0.00],
        [0.16, 0.02, 0.00],
        [0.10, -0.02, 0.05],
        [0.16, 0.02, 0.05],
    ]
    out = extent_from_points(corners)
    assert out["ok"] is True
    assert abs(out["length_m"] - 0.06) < 1e-9
    assert abs(out["width_m"] - 0.04) < 1e-9
    assert abs(out["height_m"] - 0.05) < 1e-9


def test_drive_jump_uses_baseline_delta_not_absolute_level():
    quiet = detect_signal_jump([400, 410, 390], [405, 415, 400], noise_floor=40)
    jumped = detect_signal_jump([20, 22, 18], [20, 180, 190], noise_floor=40)
    assert quiet["jumped"] is False
    assert jumped["jumped"] is True
    assert jumped["peak_delta"] > quiet["peak_delta"]


def test_grasp_judge_requires_aperture_and_drive_jump():
    blocked = classify_gripper_close(
        command_deg=0.0, measured_deg=18.0, baseline_empty_deg=4.0, margin_deg=4.0
    )
    empty = classify_gripper_close(
        command_deg=0.0, measured_deg=5.0, baseline_empty_deg=4.0, margin_deg=4.0
    )
    jump = detect_signal_jump([10, 12, 11], [10, 80, 90], noise_floor=20)
    flat = detect_signal_jump([10, 12, 11], [11, 12, 10], noise_floor=20)
    yes = judge_grasp_contact(gripper_cue=blocked, load_jump=jump, current_jump=flat)
    no = judge_grasp_contact(gripper_cue=empty, load_jump=jump, current_jump=jump)
    hold = judge_grasp_contact(gripper_cue=blocked, load_jump=flat, current_jump=flat)
    assert yes["contact"] is True
    assert yes["reason"] == "aperture_and_drive_jump"
    assert no["contact"] is False
    assert no["reason"] == "drive_jump_without_aperture"
    assert hold["contact"] is False
    assert hold["reason"] == "aperture_without_drive_jump"
