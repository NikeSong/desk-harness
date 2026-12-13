#!/usr/bin/env python3
"""P0/P1.5-ish: report XY error of hybrid locate vs simulator GT (scoreboard only)."""

from __future__ import annotations

import json
import time

import numpy as np

from desk_harness.adapters.embodiment.so101_mujoco import So101MujocoEmbodiment
from desk_harness.config_loader import project_root
from desk_harness.skills.runtime import SkillRuntime


def main() -> int:
    root = project_root()
    emb = So101MujocoEmbodiment(root, task="place_red_in_plate", images=True)
    emb.reset(seed=0)
    skills = SkillRuntime(emb, measure_backend="hybrid", perception_cfg={"backend": "hybrid"})
    rows = []
    for name in ("red", "blue", "green", "yellow", "orange", "plate"):
        m = skills.locate(name)
        gt = emb.body_position("plate" if name == "plate" else name)
        if m.get("ok"):
            err = float(np.linalg.norm(np.asarray(m["xyz"][:2]) - gt[:2]))
            rows.append({"query": name, "xy_err_m": err, "xy_err_mm": err * 1000, "ok": True})
        else:
            rows.append({"query": name, "ok": False, "reason": m.get("reason")})
    errs = [r["xy_err_m"] for r in rows if r.get("ok")]
    summary = {
        "median_xy_err_m": float(np.median(errs)) if errs else None,
        "median_xy_err_mm": float(np.median(errs) * 1000) if errs else None,
        "target_p1_5_mm": 15.0,
        "pass_p1_5": bool(errs) and float(np.median(errs) * 1000) <= 15.0,
        "rows": rows,
    }
    out = root / "runs" / f"p0_measure_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    emb.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
