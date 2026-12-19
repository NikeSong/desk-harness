"""Contact cues from joint tracking. Not a task-success signal."""

from __future__ import annotations

from typing import Any

import numpy as np


def fit_empty_close_baseline(samples_deg: list[float] | np.ndarray) -> dict[str, Any]:
    """Empty jaws usually stop above 0 deg. The baseline is that measured stop."""
    vals = np.asarray(list(samples_deg), dtype=float).reshape(-1)
    if vals.size == 0 or not np.isfinite(vals).all():
        return {"ok": False, "reason": "no_baseline_samples"}
    return {
        "ok": True,
        "empty_close_deg": float(np.median(vals)),
        "spread_deg": float(np.max(vals) - np.min(vals)),
        "n": int(vals.size),
    }


def classify_gripper_close(
    *,
    command_deg: float,
    measured_deg: float,
    baseline_empty_deg: float | None,
    margin_deg: float = 4.0,
    close_command_max_deg: float = 15.0,
) -> dict[str, Any]:
    """Rigid-object cue: jaws stop wider than the empty-close baseline."""
    if baseline_empty_deg is None:
        return {"ok": False, "reason": "baseline_missing", "contact": False}
    if float(command_deg) > float(close_command_max_deg):
        return {
            "ok": True,
            "reason": "not_a_close_command",
            "contact": False,
            "measured_deg": float(measured_deg),
        }
    threshold = float(baseline_empty_deg) + float(margin_deg)
    blocked = float(measured_deg) > threshold and float(measured_deg) > float(command_deg) + 1.0
    return {
        "ok": True,
        "reason": "gripper_blocked" if blocked else "empty_close",
        "contact": bool(blocked),
        "measured_deg": float(measured_deg),
        "baseline_empty_deg": float(baseline_empty_deg),
        "threshold_deg": threshold,
        "aperture_above_empty_deg": float(measured_deg) - float(baseline_empty_deg),
    }


def _finite_series(samples: list[float] | np.ndarray | None) -> np.ndarray | None:
    if samples is None:
        return None
    vals = np.asarray(list(samples), dtype=float).reshape(-1)
    if vals.size == 0 or not np.isfinite(vals).all():
        return None
    return vals


def detect_signal_jump(
    baseline_samples: list[float] | np.ndarray | None,
    active_samples: list[float] | np.ndarray | None,
    *,
    noise_floor: float,
    spread_gain: float = 4.0,
) -> dict[str, Any]:
    """Jump relative to a just-measured baseline. Absolute level is not the decision."""
    base = _finite_series(baseline_samples)
    active = _finite_series(active_samples)
    if base is None or active is None:
        return {"ok": False, "reason": "telemetry_missing", "jumped": False}
    baseline = float(np.median(base))
    spread = float(np.median(np.abs(base - baseline)))
    threshold = max(float(noise_floor), float(spread_gain) * spread)
    deltas = np.abs(active - baseline)
    peak = float(np.max(deltas))
    jumped = peak >= threshold
    return {
        "ok": True,
        "jumped": bool(jumped),
        "baseline": baseline,
        "baseline_spread": spread,
        "peak_delta": peak,
        "threshold": threshold,
        "reason": "jump" if jumped else "no_jump",
    }


def judge_grasp_contact(
    *,
    gripper_cue: dict[str, Any],
    load_jump: dict[str, Any] | None = None,
    current_jump: dict[str, Any] | None = None,
    arm_cue: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine aperture, optional arm stall, and load/current jumps.

    A grasp cue requires the jaws to stop wider than the empty close, plus a
    jump in Present_Load or Present_Current relative to the pre-close baseline.
    """
    if arm_cue and arm_cue.get("reason") == "control_fault":
        return {
            "ok": True,
            "contact": False,
            "reason": "control_fault",
            "control_reason": arm_cue.get("control_reason"),
        }
    if not gripper_cue.get("ok"):
        return {
            "ok": False,
            "contact": False,
            "reason": gripper_cue.get("reason") or "gripper_cue_unavailable",
        }

    aperture = bool(gripper_cue.get("contact"))
    load_ok = bool(load_jump and load_jump.get("ok"))
    current_ok = bool(current_jump and current_jump.get("ok"))
    telemetry = load_ok or current_ok
    jumped = bool((load_ok and load_jump.get("jumped")) or (current_ok and current_jump.get("jumped")))

    if aperture and telemetry and jumped:
        reason = "aperture_and_drive_jump"
        contact = True
    elif aperture and not telemetry:
        reason = "aperture_only_telemetry_missing"
        contact = True
    elif aperture and telemetry and not jumped:
        reason = "aperture_without_drive_jump"
        contact = False
    elif (not aperture) and jumped:
        reason = "drive_jump_without_aperture"
        contact = False
    else:
        reason = "no_grasp_cue"
        contact = False

    return {
        "ok": True,
        "contact": contact,
        "reason": reason,
        "aperture_blocked": aperture,
        "load_jumped": bool(load_ok and load_jump.get("jumped")),
        "current_jumped": bool(current_ok and current_jump.get("jumped")),
        "telemetry_available": telemetry,
        "gripper": gripper_cue,
        "load_jump": load_jump,
        "current_jump": current_jump,
    }


def classify_arm_contact(diagnosis: dict[str, Any]) -> dict[str, Any]:
    """Arm contact only after control faults have been ruled out."""
    reason = str(diagnosis.get("reason") or "")
    if reason in {"comm_fault", "comm_delay", "ik_unsolved", "ik_residual", "joint_limit", "step_limit"}:
        return {
            "ok": True,
            "contact": False,
            "reason": "control_fault",
            "control_reason": reason,
        }
    stalled = bool(diagnosis.get("tracking_stall")) and bool(diagnosis.get("command_fully_issued"))
    return {
        "ok": True,
        "contact": stalled,
        "reason": "possible_block" if stalled else "no_block",
        "control_reason": reason,
    }
