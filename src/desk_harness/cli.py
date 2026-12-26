from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from desk_harness.adapters.embodiment.factory import build_embodiment
from desk_harness.adapters.model.factory import build_model
from desk_harness.config_loader import load_run_config, project_root
from desk_harness.loop import EpisodeResult, run_episode
from desk_harness.session_log import SessionLog


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Desk Harness SO-101 eval (harness vs naive)")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--mode", choices=["harness", "naive"], default=None)
    parser.add_argument("--provider", default=None, help="rule|glm|qwen|openai|deepseek|deepseek_vision|demonroute")
    parser.add_argument("--task", default=None)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-agent-turns", type=int, default=None)
    parser.add_argument(
        "--measure-backend",
        choices=["yolo_world", "hybrid", "privileged"],
        default=None,
    )
    parser.add_argument("--compare", action="store_true", help="Run harness then naive with same seeds")
    parser.add_argument("--seed", type=int, default=None, help="Override first seed only (smoke)")
    parser.add_argument("--no-images", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_run_config(args.config)
    run = cfg["run"]
    root: Path = cfg["root"]

    if args.provider:
        from desk_harness.config_loader import load_yaml

        providers = load_yaml(root / "config" / "providers.yaml")
        provider_cfg = dict(providers["providers"][args.provider])
        provider_cfg["name"] = args.provider
        cfg["provider"] = provider_cfg
    if args.mode:
        run["mode"] = args.mode
    if args.task:
        run["task"] = args.task
    if args.episodes is not None:
        run["episodes"] = args.episodes
    if args.max_steps is not None:
        run["max_steps"] = args.max_steps
    if args.max_agent_turns is not None:
        run["max_agent_turns"] = args.max_agent_turns
    if args.measure_backend:
        run["measure_backend"] = args.measure_backend
    if args.no_images:
        run["images"] = False

    seeds = list(run.get("seeds") or list(range(int(run.get("episodes", 1)))))
    if args.episodes is not None:
        seeds = seeds[: args.episodes]
        if len(seeds) < args.episodes:
            seeds = list(range(args.episodes))
    if args.seed is not None:
        seeds = [args.seed]

    modes = ["harness", "naive"] if args.compare else [run.get("mode") or "harness"]
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = root / run.get("log_dir", "runs") / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"task": run["task"], "provider": cfg["provider"]["name"], "modes": {}}

    for mode in modes:
        results: list[EpisodeResult] = []
        for seed in seeds:
            # Fresh embodiment per episode (MuJoCo model lifecycle)
            embodiment = build_embodiment(cfg["robot"], run, root)
            model = build_model(cfg["provider"])
            log_path = out_dir / f"{mode}_seed{seed}.jsonl"
            log = SessionLog(log_path)
            try:
                result = run_episode(
                    embodiment=embodiment,
                    model=model,
                    log=log,
                    mode=mode,
                    task=run["task"],
                    seed=int(seed),
                    max_steps=int(run.get("max_steps", 1800)),
                    max_agent_turns=int(run.get("max_agent_turns", 40)),
                    measure_backend=str(run.get("measure_backend", "yolo_world")),
                    enable_ik=bool(run.get("enable_ik", True)),
                    control_hz=int(cfg["robot"].get("control_hz", 30)),
                    provider_name=cfg["provider"]["name"],
                    attach_images=bool(run.get("images", True)),
                    perception_cfg=cfg.get("perception"),
                    robot_cfg=cfg.get("robot"),
                    tools_cfg=cfg.get("tools"),
                )
            finally:
                log.close()
                embodiment.close()
            results.append(result)
            print(
                f"[{mode}] seed={seed} success={result.success} steps={result.steps} turns={result.turns}",
                flush=True,
            )

        n = len(results) or 1
        rate = sum(1 for r in results if r.success) / n
        summary["modes"][mode] = {
            "success_rate": rate,
            "episodes": [
                {
                    "seed": r.seed,
                    "success": r.success,
                    "steps": r.steps,
                    "turns": r.turns,
                    "log": r.log_path,
                    "reason": r.reason,
                }
                for r in results
            ],
        }
        print(f"[{mode}] success_rate={rate:.0%} ({sum(1 for r in results if r.success)}/{len(results)})")

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
