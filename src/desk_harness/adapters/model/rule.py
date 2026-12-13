from __future__ import annotations

import uuid
from typing import Any

from .base import ModelAdapter, ModelMessage, ModelResponse, ToolCall


class RuleAdapter(ModelAdapter):
    """Local stub with no scripted tasks and no object catalog."""

    name = "rule"
    supports_vision = False
    supports_tools = True

    def __init__(self, cfg: dict[str, Any] | None = None):
        self.cfg = cfg or {}
        self.supports_vision = bool(self.cfg.get("supports_vision", False))
        self._unsupported = True
        self._refuse_reason = "not_supported"
        self._phase = 0

    def reset_episode(self, instruction: str) -> None:
        self._phase = 0
        self._unsupported = True
        self._refuse_reason = "not_supported"

    def complete(
        self,
        messages: list[ModelMessage],
        tools: list[dict[str, Any]] | None = None,
        *,
        images: dict[str, Any] | None = None,
    ) -> ModelResponse:
        self._phase += 1
        return ModelResponse(
            text="",
            tool_calls=[
                ToolCall(
                    id=f"rule-{uuid.uuid4().hex[:8]}",
                    name="done",
                    arguments={"reason": self._refuse_reason},
                )
            ],
        )
