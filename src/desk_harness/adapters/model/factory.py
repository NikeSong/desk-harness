from __future__ import annotations

from typing import Any

from .base import ModelAdapter
from .openai_compat import OpenAICompatAdapter
from .rule import RuleAdapter


def build_model(cfg: dict[str, Any]) -> ModelAdapter:
    kind = cfg.get("kind") or cfg.get("name")
    if kind == "rule":
        return RuleAdapter(cfg)
    if kind == "openai_compat":
        return OpenAICompatAdapter(cfg)
    raise ValueError(f"Unknown model provider kind: {kind}")
