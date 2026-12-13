from __future__ import annotations

import re
import uuid
from typing import Any

from .base import ModelAdapter, ModelMessage, ModelResponse, ToolCall

_COLORS = ("red", "blue", "green", "yellow", "orange")


class RuleAdapter(ModelAdapter):
    """No-LLM planner that emits the canonical tool sequence for place/stack instructions."""

    name = "rule"
    supports_vision = False
    supports_tools = True

    def __init__(self, cfg: dict[str, Any] | None = None):
        self.cfg = cfg or {}
        self.supports_vision = bool(self.cfg.get("supports_vision", False))
        self._phase = 0
        self._target = "red"
        self._base: str | None = None
        self._mode = "place"

    def reset_episode(self, instruction: str) -> None:
        self._phase = 0
        text = instruction.lower()
        self._mode = "stack" if ("stack" in text or " on " in text or "on top of" in text) else "place"
        self._target = "red"
        self._base = None
        # Prefer explicit patterns over color-word order in _COLORS (which wrongly
        # picks "red" first in "pick up the blue ... on the red").
        patterns = [
            r"stack\s+(\w+)\s+on\s+(?:top\s+of\s+)?(?:the\s+)?(\w+)",
            r"pick up the (\w+).*?(?:place it |put it )?(?:on top of|on)(?: the)? (\w+)",
            r"place (?:the )?(\w+).*?(?:on top of|on)(?: the)? (\w+)",
            r"把(.{1,6}?)(?:方块|块)?放在(.{1,6}?)(?:方块|块)?(?:上面|上)",
        ]
        zh = {"红": "red", "蓝": "blue", "绿": "green", "黄": "yellow", "橙": "orange"}
        matched = False
        for pat in patterns:
            m = re.search(pat, text if "把" not in pat else instruction)
            if not m:
                continue
            a, b = m.group(1), m.group(2)
            for ch, c in zh.items():
                if ch in a:
                    a = c
                if ch in b:
                    b = c
            a = a.strip().lower().replace("cube", "").strip()
            b = b.strip().lower().replace("cube", "").strip().replace("plate", "plate")
            if a in _COLORS or a == "plate":
                self._target = a if a in _COLORS else "red"
                self._base = b if b in _COLORS or b == "plate" else b
                if self._base in _COLORS or self._base == "plate":
                    self._mode = "stack" if self._base != "plate" else "place"
                matched = True
                break
        if not matched:
            # Appearance order, not palette order.
            hits = sorted((text.find(c), c) for c in _COLORS if c in text)
            found = [c for _, c in hits]
            self._target = found[0] if found else "red"
            self._base = found[1] if self._mode == "stack" and len(found) > 1 else None
            if "plate" in text and self._mode == "place":
                self._base = None  # place uses plate default

    def complete(
        self,
        messages: list[ModelMessage],
        tools: list[dict[str, Any]] | None = None,
        *,
        images: dict[str, Any] | None = None,
    ) -> ModelResponse:
        # Bootstrap target from latest system/user text if needed
        for msg in reversed(messages):
            if msg.role == "user" and isinstance(msg.content, str) and self._phase == 0:
                if "instruction:" in msg.content.lower() or any(c in msg.content.lower() for c in _COLORS):
                    self.reset_episode(msg.content)
                break

        plan = [
            ("observe_desk", {}),
            ("locate", {"query": self._target}),
            ("pick", {"query": self._target}),
            (
                "place",
                {"query": self._base} if self._base else {"query": "plate"},
            ),
            ("verify_task", {}),
            ("done", {}),
        ]
        if self._phase >= len(plan):
            return ModelResponse(text="done", tool_calls=[])
        name, args = plan[self._phase]
        self._phase += 1
        return ModelResponse(
            text=f"rule:{name}",
            tool_calls=[ToolCall(id=str(uuid.uuid4()), name=name, arguments=args)],
        )
