"""Separate control faults from a motion that simply did not arrive."""

from __future__ import annotations

from typing import Any

import numpy as np


def _vec(values: Any, n: int = 6) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size < n:
        raise ValueError(f"expected {n} joint values, got {arr.size}")
    return arr[:n]


def diagnose_command(
    *,
    requested: Any,
    sent: Any,
    measured: Any,
    read_ok: bool = True,
    joint_limit_clipped: bool = False,
    step_limit_clipped: bool = False,
    latency_s: float | None = None,
    latency_limit_s: float = 0.25,
    ik_ok: bool | None = None,
    ik_error_m: float | None = None,
    ik_tol_m: float = 0.025,
    track_tol_deg: float = 3.0,
) -> dict[str, Any]:
    """Classify one command cycle.

    Order is fixed: communication, IK, joint limits, step limits, then tracking.
    ``tracking_stall`` means the command was fully issued and the joints still
    did not follow. It is a candidate blockage, not a task result.
    """
    if not read_ok:
        return {
            "ok": False,
            "reason": "comm_fault",
            "command_fully_issued": False,
            "tracking_stall": False,
        }
    if latency_s is not None and float(latency_s) > float(latency_limit_s):
        return {
            "ok": False,
            "reason": "comm_delay",
            "latency_s": float(latency_s),
            "command_fully_issued": False,
            "tracking_stall": False,
        }
    if ik_ok is False:
        return {
            "ok": False,
            "reason": "ik_unsolved",
            "ik_error_m": None if ik_error_m is None else float(ik_error_m),
            "command_fully_issued": False,
            "tracking_stall": False,
        }
    if ik_error_m is not None and float(ik_error_m) > float(ik_tol_m):
        return {
            "ok": False,
            "reason": "ik_residual",
            "ik_error_m": float(ik_error_m),
            "command_fully_issued": False,
            "tracking_stall": False,
        }

    req = _vec(requested)
    cmd = _vec(sent)
    meas = _vec(measured)
    track_err = float(np.max(np.abs(meas - cmd)))
    issued_err = float(np.max(np.abs(cmd - req)))
    fully_issued = (not joint_limit_clipped) and (not step_limit_clipped) and issued_err <= 1e-3

    if joint_limit_clipped:
        return {
            "ok": False,
            "reason": "joint_limit",
            "command_fully_issued": False,
            "tracking_stall": False,
            "track_error_deg": track_err,
            "issued_error_deg": issued_err,
        }
    if step_limit_clipped:
        reached_sent = track_err <= float(track_tol_deg)
        return {
            "ok": reached_sent,
            "reason": "step_limit",
            "command_fully_issued": False,
            "tracking_stall": False,
            "track_error_deg": track_err,
            "issued_error_deg": issued_err,
        }
    if track_err <= float(track_tol_deg):
        return {
            "ok": True,
            "reason": "reached",
            "command_fully_issued": fully_issued,
            "tracking_stall": False,
            "track_error_deg": track_err,
        }
    return {
        "ok": False,
        "reason": "tracking_stall",
        "command_fully_issued": fully_issued,
        "tracking_stall": bool(fully_issued),
        "track_error_deg": track_err,
    }
