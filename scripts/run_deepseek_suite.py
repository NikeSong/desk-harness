#!/usr/bin/env python3
"""DeepSeek suite — camera-only perception (no privileged GT for the agent)."""

from __future__ import annotations

import json
import os
import time

from desk_harness.adapters.embodiment.factory import build_embodiment
from desk_harness.adapters.model.factory import build_model
from desk_harness.config_loader import load_run_config, load_yaml, project_root
from desk_harness.loop import run_episode
from desk_harness.session_log import SessionLog

TASKS = [
    "place_red_in_plate",
    "place_blue_in_plate",
    "place_green_in_plate",
    "stack_red_on_blue",
    "stack_blue_on_red",
]

SEED = 0


def main() -> int:
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise SystemExit("Set DEEPSEEK_API_KEY in the environment (do not commit keys).")

    root = project_root()
    cfg = load_run_config()
    providers = load_yaml(root / "config" / "providers.yaml")
    provider_cfg = dict(providers["providers"]["deepseek"])
    provider_cfg["name"] = "deepseek"
    robot = cfg["robot"]
    run = dict(cfg["run"])
    # Render cameras for harness perception; do NOT send pixels to DeepSeek.
    run["images"] = True
    run["measure_backend"] = "color_plane"
    run["provider"] = "deepseek"

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = root / "runs" / f"deepseek_camonly_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    modes = {
        "harness": {"max_steps": 1800, "max_agent_turns": 16},
        "naive": {"max_steps": 450, "max_agent_turns": 5},
    }

    summary: dict = {
        "provider": "deepseek",
        "model": provider_cfg.get("model"),
        "seed": SEED,
        "measure_backend": "color_plane",
        "fairness": "camera_only_no_gt_poses; naive gets same camera measurements as text, differs only by raw-joint action interface",
        "tasks": {},
    }

    for task in TASKS:
        summary["tasks"][task] = {}
        for mode, budget in modes.items():
            run["task"] = task
            embodiment = build_embodiment(robot, run, root)
            model = build_model(provider_cfg)
            log_path = out_dir / f"{task}__{mode}.jsonl"
            log = SessionLog(log_path)
            print(f"==> {mode} | {task} | color_plane", flush=True)
            try:
                result = run_episode(
                    embodiment=embodiment,
                    model=model,
                    log=log,
                    mode=mode,
                    task=task,
                    seed=SEED,
                    max_steps=budget["max_steps"],
                    max_agent_turns=budget["max_agent_turns"],
                    measure_backend="color_plane",
                    enable_ik=True,
                    control_hz=int(robot.get("control_hz", 30)),
                    provider_name="deepseek",
                    attach_images=False,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"ERROR {mode} {task}: {exc}", flush=True)
                summary["tasks"][task][mode] = {
                    "success": False,
                    "error": str(exc),
                    "log": str(log_path),
                }
                log.emit("episode.error", error=str(exc))
                log.close()
                embodiment.close()
                continue
            log.close()
            embodiment.close()
            summary["tasks"][task][mode] = {
                "success": result.success,
                "steps": result.steps,
                "turns": result.turns,
                "reason": result.reason,
                "log": result.log_path,
            }
            print(
                f"    gt_success={result.success} steps={result.steps} turns={result.turns} reason={result.reason}",
                flush=True,
            )

    for mode in modes:
        xs = [summary["tasks"][t][mode] for t in TASKS if mode in summary["tasks"][t]]
        ok = sum(1 for x in xs if x.get("success"))
        summary[f"{mode}_success_rate"] = ok / max(1, len(xs))
        summary[f"{mode}_successes"] = f"{ok}/{len(xs)}"

    path = out_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in summary if k != "tasks"}, indent=2, ensure_ascii=False))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
