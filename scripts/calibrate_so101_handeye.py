#!/usr/bin/env python3
"""Probe / seed SO-101 (打磨院 / Seeed) hand-eye calibration for desk-harness.

Default: write Seeed+benchmark standard extrinsics into config/calib/so101_real/cameras.yaml
and, if the follower is connected, print live FK×T_tcp_cam wrist pose vs TCP.

Usage:
  pixi run python scripts/calibrate_so101_handeye.py --seed
  pixi run python scripts/calibrate_so101_handeye.py --probe   # needs real bus + URDF
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CALIB_PATH = ROOT / "config" / "calib" / "so101_real" / "cameras.yaml"

# Seeed SO-ARM101_CAMERA_MOUNT in gripper body (so101-benchmark wrist_camera.xml)
_GRIPPER_CAM_POS = [0.002499996265, 0.07145211723, -0.003222625645]
_GRIPPER_CAM_QUAT_WXYZ = [0.9762960071, -0.2164396139, 0.0, 0.0]
# URDF gripper_frame_joint relative to gripper_link
_TCP_XYZ = [-0.0079, -0.000218121, -0.0981274]
_TCP_RPY = (0.0, 3.14159, 0.0)  # ≈ (0, π, 0)


def _quat_wxyz_to_mat(q: list[float]) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    n = (w * w + x * x + y * y + z * z) ** 0.5
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _rpy_to_mat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cp * cy, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [cp * sy, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )


def compute_t_tcp_cam() -> tuple[np.ndarray, np.ndarray]:
    T_g_tcp = np.eye(4)
    T_g_tcp[:3, :3] = _rpy_to_mat(*_TCP_RPY)
    T_g_tcp[:3, 3] = np.asarray(_TCP_XYZ, dtype=float)
    T_g_cam = np.eye(4)
    T_g_cam[:3, :3] = _quat_wxyz_to_mat(_GRIPPER_CAM_QUAT_WXYZ)
    T_g_cam[:3, 3] = np.asarray(_GRIPPER_CAM_POS, dtype=float)
    T_tcp_cam = np.linalg.inv(T_g_tcp) @ T_g_cam
    return T_tcp_cam[:3, 3].copy(), T_tcp_cam[:3, :3].copy()


def standard_yaml_doc(pos: np.ndarray, mat: np.ndarray) -> dict:
    return {
        "front": {
            "mode": "static",
            "pos": [0.45, 0.0, 0.35],
            "mat": [
                [0.0, -0.8660254038, 0.5],
                [1.0, 0.0, 0.0],
                [0.0, 0.5, 0.8660254038],
            ],
            "fovy_deg": 45,
            "source": "so101-benchmark/common.xml",
        },
        "wrist": {
            "mode": "eye_in_hand",
            "parent_frame": "gripper_frame_link",
            "pos": [float(x) for x in pos],
            "mat": [[float(x) for x in row] for row in mat],
            "fovy_deg": 65,
            "gripper_local_pos": list(_GRIPPER_CAM_POS),
            "gripper_local_quat_wxyz": list(_GRIPPER_CAM_QUAT_WXYZ),
            "source": "so101-benchmark/wrist_camera.xml (Seeed)",
        },
    }


def seed_yaml(*, write: bool) -> dict:
    pos, mat = compute_t_tcp_cam()
    doc = standard_yaml_doc(pos, mat)
    header = (
        "# SO-101 打磨院 / Seeed 标准外参（与 so101-benchmark 对齐）\n"
        "# wrist.mode=eye_in_hand → runtime FK(gripper_frame) × T_tcp_cam\n"
        "# Regenerate: python scripts/calibrate_so101_handeye.py --seed --write\n"
    )
    text = header + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)
    if write:
        CALIB_PATH.parent.mkdir(parents=True, exist_ok=True)
        CALIB_PATH.write_text(text, encoding="utf-8")
        print(f"wrote {CALIB_PATH}")
    else:
        print(text)
    return doc


def probe_live() -> int:
    sys.path.insert(0, str(ROOT / "src"))
    from desk_harness.adapters.embodiment.so101_real import So101RealEmbodiment
    from desk_harness.config_loader import load_yaml, project_root

    root = project_root()
    cfg = load_yaml(root / "config" / "robots" / "so101_real.yaml")
    emb = So101RealEmbodiment(cfg, project_root=root)
    try:
        emb.connect()
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "reason": f"connect_failed:{exc}"}, indent=2))
        return 1
    try:
        tcp = emb.end_effector_transform()
        front = emb.camera_calibration("front")
        wrist = emb.camera_calibration("wrist")
        out = {
            "ok": True,
            "agent_pos_deg": [float(x) for x in emb.get_obs()["agent_pos"]],
            "tcp_xyz": None if tcp is None else [float(x) for x in tcp[:3, 3]],
            "front": {
                "pos": [float(x) for x in front["pos"]],
                "fovy_deg": float(front["fovy_deg"]),
                "mode": front.get("mode"),
                "source": front.get("source"),
            },
            "wrist": {
                "pos": [float(x) for x in wrist["pos"]],
                "fovy_deg": float(wrist["fovy_deg"]),
                "mode": wrist.get("mode"),
                "source": wrist.get("source"),
                "tcp_xyz": (
                    None
                    if wrist.get("tcp_xyz") is None
                    else [float(x) for x in wrist["tcp_xyz"]]
                ),
            },
            "note": (
                "wrist.pos should track near TCP with Seeed offset (~7cm along jaw / "
                "mount axis). If mode!=eye_in_hand, FK/URDF is missing."
            ),
        }
        print(json.dumps(out, indent=2))
        return 0 if wrist.get("mode") == "eye_in_hand" else 2
    finally:
        try:
            emb.close()
        except Exception:  # noqa: BLE001
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", action="store_true", help="print/write Seeed standard YAML")
    ap.add_argument("--write", action="store_true", help="with --seed, write cameras.yaml")
    ap.add_argument("--probe", action="store_true", help="connect real arm and print live calib")
    args = ap.parse_args()
    if not args.seed and not args.probe:
        args.seed = True
        args.write = True
    if args.seed:
        seed_yaml(write=bool(args.write))
    if args.probe:
        return probe_live()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
