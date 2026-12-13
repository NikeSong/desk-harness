#!/usr/bin/env python3
"""Daily-task protocol runner (T1–T5). Uses NL instructions; not color-bench coupling."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from desk_harness.adapters.embodiment.factory import build_embodiment
from desk_harness.adapters.model.factory import build_model
from desk_harness.config_loader import load_run_config, load_yaml, project_root
from desk_harness.loop import run_episode
from desk_harness.session_log import SessionLog

# Map protocol IDs → current sandbox embodiment tasks (until dedicated daily worlds exist).
# Instruction text is what the model sees; sandbox task only builds a Mujoco scene.
TASKS = [
    {"id": "T1", "instruction": "Pick up the red cube and place it in the plate.", "sandbox": "place_red_in_plate"},
    {"id": "T2", "instruction": "Pick up the blue cube (even if partially occluded) and place it in the plate.", "sandbox": "place_blue_in_plate"},
    {"id": "T3", "instruction": "Carefully place the green cube fully inside the plate.", "sandbox": "place_green_in_plate"},
    {"id": "T4", "instruction": "Stack the red cube on the blue cube.", "sandbox": "stack_red_on_blue"},
    {"id": "T5", "instruction": "Pick up the yellow cube and place it in the plate. If you started on another color, correct to yellow.", "sandbox": "place_yellow_in_plate"},
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="rule")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ids", nargs="*", default=[t["id"] for t in TASKS])
    args = parser.parse_args()

    root = project_root()
    cfg = load_run_config()
    providers = load_yaml(root / "config" / "providers.yaml")
    if args.provider not in providers["providers"]:
        raise SystemExit(f"Unknown provider {args.provider}")
    provider_cfg = dict(providers["providers"][args.provider])
    provider_cfg["name"] = args.provider

    out = root / "runs" / f"daily_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    summary = {"provider": args.provider, "tasks": {}}

    for spec in TASKS:
        if spec["id"] not in args.ids:
            continue
        run = dict(cfg["run"])
        run["task"] = spec["sandbox"]
        run["images"] = True
        run["measure_backend"] = "hybrid"
        emb = build_embodiment(cfg["robot"], run, root)
        # Override instruction visible to the agent
        model = build_model(provider_cfg)
        log = SessionLog(out / f"{spec['id']}.jsonl")
        print(f"==> {spec['id']}: {spec['instruction']}", flush=True)
        try:
            # Inject NL protocol instruction after reset via monkeypatch on pack
            result = run_episode(
                embodiment=emb,
                model=model,
                log=log,
                mode="harness",
                task=spec["sandbox"],
                seed=args.seed,
                max_steps=1800,
                max_agent_turns=16,
                measure_backend="hybrid",
                enable_ik=True,
                control_hz=30,
                provider_name=args.provider,
                attach_images=True,
                perception_cfg=cfg.get("perception"),
                instruction_override=spec["instruction"],
            )
            # Re-label for protocol reporting
            summary["tasks"][spec["id"]] = {
                "instruction": spec["instruction"],
                "sandbox_task": spec["sandbox"],
                "success": result.success,
                "steps": result.steps,
                "turns": result.turns,
                "log": result.log_path,
            }
            print(f"    success={result.success} steps={result.steps}", flush=True)
        finally:
            log.close()
            emb.close()

    ok = sum(1 for v in summary["tasks"].values() if v.get("success"))
    n = len(summary["tasks"]) or 1
    summary["success_rate"] = ok / n
    summary["successes"] = f"{ok}/{n}"
    path = out / "summary.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in summary if k != "tasks"}, indent=2))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
