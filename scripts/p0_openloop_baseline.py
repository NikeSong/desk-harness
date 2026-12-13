#!/usr/bin/env python3
"""P0.3 open-loop baseline: one-shot locate then blind IK pick/place (no agent loop)."""

from __future__ import annotations

import json
import time
from pathlib import Path

from desk_harness.adapters.embodiment.so101_mujoco import So101MujocoEmbodiment
from desk_harness.config_loader import project_root
from desk_harness.perception.grounding.factory import build_grounder
from desk_harness.perception.measure import locate_object
from desk_harness.skills.runtime import SkillRuntime


def main() -> int:
    root = project_root()
    out = root / "runs" / f"p0_openloop_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in range(3):
        emb = So101MujocoEmbodiment(root, task="place_red_in_plate", images=True)
        emb.reset(seed=seed)
        skills = SkillRuntime(emb, measure_backend="hybrid", perception_cfg={"backend": "hybrid"})
        # One-shot measure then execute without re-perceive / verify loop
        loc = skills.locate("red")
        ok_pick = False
        ok_place = False
        if loc.get("ok"):
            pr = skills.pick("red")
            ok_pick = bool(pr.get("ok"))
            if ok_pick:
                pl = skills.place("plate")
                ok_place = bool(pl.get("ok"))
        gt = emb.ground_truth_success()
        results.append({"seed": seed, "locate": loc.get("ok"), "pick": ok_pick, "place": ok_place, "gt_success": gt})
        emb.close()
    rate = sum(1 for r in results if r["gt_success"]) / max(1, len(results))
    summary = {"success_rate": rate, "episodes": results, "note": "open_loop_one_shot"}
    path = out / "summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
