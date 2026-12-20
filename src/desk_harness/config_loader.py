from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

_ENV_PATTERN = re.compile(r"\$\{([^}:]+)(?::([^}]*))?\}")


def _expand(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if not isinstance(value, str):
        return value

    def repl(match: re.Match[str]) -> str:
        key, default = match.group(1), match.group(2)
        return os.environ.get(key, default if default is not None else "")

    return _ENV_PATTERN.sub(repl, value)


def load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return _expand(data)


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_local_env(path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from a gitignored .env. Existing environment wins."""
    env_path = path or (project_root() / ".env")
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


def load_run_config(path: Path | None = None) -> dict[str, Any]:
    root = project_root()
    load_local_env(root / ".env")
    run = load_yaml(path or root / "config" / "run.yaml")
    providers = load_yaml(root / "config" / "providers.yaml")
    active = run.get("provider") or providers.get("active") or "rule"
    if active.startswith("${"):
        active = _expand(active)
    provider_cfg = dict(providers["providers"][active])
    provider_cfg["name"] = active
    robot_name = run["robot"]
    robot = load_yaml(root / "config" / "robots" / f"{robot_name}.yaml")
    perception_path = root / "config" / "perception.yaml"
    perception = load_yaml(perception_path) if perception_path.exists() else {"backend": "hybrid"}
    from desk_harness.tools import load_tool_execution

    return {
        "run": run,
        "provider": provider_cfg,
        "robot": robot,
        "perception": perception,
        "tools": load_tool_execution(root / "config" / "tools.yaml"),
        "root": root,
    }
