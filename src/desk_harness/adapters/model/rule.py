from __future__ import annotations

import re
import uuid
from typing import Any

from .base import ModelAdapter, ModelMessage, ModelResponse, ToolCall

_COLORS = ("red", "blue", "green", "yellow", "orange")


class RuleAdapter(ModelAdapter):
    """No-LLM planner for *explicit* place/stack instructions only.

    Unmatched / free-form instructions are refused — never degrade to red→plate.
    """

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
        self._unsupported = False
        self._refuse_reason = "unsupported_instruction"

    def reset_episode(self, instruction: str) -> None:
        self._phase = 0
        self._unsupported = False
        self._refuse_reason = "unsupported_instruction"
        text = instruction.lower()
        self._mode = "stack" if ("stack" in text or " on " in text or "on top of" in text) else "place"
        self._target = "red"
        self._base = None
        # Prefer explicit patterns — no silent default to red→plate.
        patterns = [
            r"stack\s+(\w+)\s+on\s+(?:top\s+of\s+)?(?:the\s+)?(\w+)",
            r"pick up the (\w+).*?(?:place it |put it )?(?:on top of|onto|on|into|in)(?: the)? (\w+)",
            r"place (?:the )?(\w+).*?(?:on top of|onto|on|into|in)(?: the)? (\w+)",
            r"把(.{1,6}?)(?:方块|块)?放(?:在|到|进|入)(.{1,6}?)(?:方块|块|盘子|盘子里|盘里|上面|上|里|中)?",
        ]
        zh = {"红": "red", "蓝": "blue", "绿": "green", "黄": "yellow", "橙": "orange"}
        freeform_marks = (
            "摆成",
            "排列",
            "形状",
            "造型",
            "排成",
            "一字",
            "一条线",
            "直线",
            "一排",
            "line",
            "row",
            "arrange",
            "shape",
            "pattern",
            "layout",
            "formation",
        )
        if any(m in instruction or m in text for m in freeform_marks):
            self._unsupported = True
            self._refuse_reason = "freeform_not_supported_by_rule"
            return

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
            b = b.strip().lower().replace("cube", "").strip()
            if "plate" in b or "盘" in b:
                b = "plate"
            if a in _COLORS and (b in _COLORS or b == "plate"):
                self._target = a
                self._base = b
                self._mode = "stack" if b != "plate" else "place"
                matched = True
                break

        if not matched:
            self._unsupported = True
            self._refuse_reason = "no_explicit_place_or_stack_pattern"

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
                elif any(
                    m in msg.content
                    for m in ("摆成", "形状", "排列", "排成", "一字", "一条线", "直线", "一排")
                ):
                    self.reset_episode(msg.content)
                break

        if self._unsupported:
            if self._phase == 0:
                self._phase = 1
                return ModelResponse(
                    text="rule:done",
                    tool_calls=[
                        ToolCall(
                            id=str(uuid.uuid4()),
                            name="done",
                            arguments={
                                "reason": self._refuse_reason,
                            },
                        )
                    ],
                )
            return ModelResponse(text="done", tool_calls=[])

        plan = [
            ("observe_desk", {}),
            ("locate", {"query": self._target}),
            ("pick", {"query": self._target}),
            ("place", {"query": self._base or "plate"}),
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
