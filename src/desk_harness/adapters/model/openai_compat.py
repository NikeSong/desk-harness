from __future__ import annotations

import base64
import io
import json
import os
import time
import uuid
from typing import Any

import httpx
from PIL import Image

from desk_harness.perception.pixel_space import front_only_images, prepare_front_image

from .base import ModelAdapter, ModelMessage, ModelResponse, ToolCall

# 智谱等网关偶发掐 TLS（UNEXPECTED_EOF_WHILE_READING）；可重试的传输层错误。
_RETRYABLE = (
    httpx.TransportError,
    httpx.TimeoutException,
    httpx.RemoteProtocolError,
)


class OpenAICompatAdapter(ModelAdapter):
    def __init__(self, cfg: dict[str, Any]):
        self.name = cfg.get("name") or cfg.get("model") or "openai_compat"
        self.cfg = cfg
        key_env = cfg.get("api_key_env") or "OPENAI_API_KEY"
        self.api_key = os.environ.get(key_env, "")
        if not self.api_key:
            raise RuntimeError(f"Missing API key in env {key_env}")
        self.base_url = cfg["base_url"].rstrip("/")
        self.model = cfg["model"]
        self.supports_vision = bool(cfg.get("supports_vision", True))
        self.supports_tools = bool(cfg.get("supports_tools", True))
        self.temperature = float(cfg.get("temperature", 0.2))
        self.timeout_s = float(cfg.get("timeout_s", 120))
        self.tool_choice = cfg.get("tool_choice", "auto")
        self.max_retries = int(cfg.get("max_retries", 4))
        self.image_max_side = int(cfg.get("image_max_side", 512))

    def complete(
        self,
        messages: list[ModelMessage],
        tools: list[dict[str, Any]] | None = None,
        *,
        images: dict[str, Any] | None = None,
    ) -> ModelResponse:
        # Attach live cameras only on the latest user turn (R²SI-style image budget).
        last_user = max((i for i, m in enumerate(messages) if m.role == "user"), default=-1)
        payload_messages = []
        for i, msg in enumerate(messages):
            imgs = images if (self.supports_vision and i == last_user and msg.role == "user") else None
            payload_messages.append(
                _to_api_message(msg, imgs, self.supports_vision, max_side=self.image_max_side)
            )

        body: dict[str, Any] = {
            "model": self.model,
            "messages": payload_messages,
            "temperature": self.temperature,
        }
        if tools and self.supports_tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
            body["tool_choice"] = self.tool_choice

        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        timeout = httpx.Timeout(self.timeout_s, connect=30.0)

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                with httpx.Client(timeout=timeout, http2=False) as client:
                    resp = client.post(url, headers=headers, json=body)
                if resp.status_code in {408, 409, 425, 429, 500, 502, 503, 504}:
                    raise httpx.HTTPStatusError(
                        f"retryable HTTP {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                if resp.status_code >= 400:
                    raise RuntimeError(f"LLM HTTP {resp.status_code}: {resp.text[:800]}")
                data = resp.json()
                return _parse_response(data)
            except _RETRYABLE as exc:
                last_exc = exc
            except httpx.HTTPStatusError as exc:
                last_exc = exc
            if attempt >= self.max_retries:
                break
            # 429 needs longer cool-down than transient SSL blips.
            msg = str(last_exc or "")
            if "429" in msg:
                time.sleep(min(45.0, 4.0 * (2 ** (attempt - 1))))
            else:
                time.sleep(min(12.0, 0.6 * (2 ** (attempt - 1))))

        raise RuntimeError(
            f"LLM transport failed after {self.max_retries} tries: {last_exc}"
        ) from last_exc


def _parse_response(data: dict[str, Any]) -> ModelResponse:
    choice = data["choices"][0]["message"]
    tool_calls = []
    for tc in choice.get("tool_calls") or []:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        if not name:
            continue
        args = fn.get("arguments") or "{}"
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except json.JSONDecodeError:
                args = {}
        if not isinstance(args, dict):
            args = {}
        tool_calls.append(
            ToolCall(id=tc.get("id") or str(uuid.uuid4()), name=str(name), arguments=args)
        )
    return ModelResponse(text=choice.get("content"), tool_calls=tool_calls, raw=data)


def _to_api_message(
    msg: ModelMessage,
    images: dict[str, Any] | None,
    supports_vision: bool,
    *,
    max_side: int,
) -> dict[str, Any]:
    if msg.role == "tool":
        out: dict[str, Any] = {
            "role": "tool",
            "tool_call_id": msg.tool_call_id or "",
            "content": msg.content
            if isinstance(msg.content, str)
            else json.dumps(msg.content, ensure_ascii=False, default=str),
        }
        if msg.name:
            out["name"] = msg.name
        return out

    if msg.role == "assistant" and msg.tool_calls:
        return {
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments or {}, ensure_ascii=False),
                    },
                }
                for tc in msg.tool_calls
            ],
        }

    pointing = front_only_images(images) if (msg.role == "user" and supports_vision) else None
    if pointing:
        content: list[dict[str, Any]] = [{"type": "text", "text": str(msg.content)}]
        arr = pointing["front"]
        img = prepare_front_image(arr, max_side=max_side)
        sw, sh = img.size
        content.append(
            {
                "type": "text",
                "text": (
                    f"[camera:front] The image below is {sw}x{sh} pixels. "
                    "Origin is the top-left. u increases right, v increases down. "
                    "Red ticks on the top edge are u; green ticks on the left edge are v. "
                    "pixel_hint=[u,v] must be in THIS image. Do not rescale to any other resolution."
                ),
            }
        )
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": _image_data_url(img, quality=80),
                    "detail": "auto",
                },
            }
        )
        return {"role": "user", "content": content}

    return {"role": msg.role, "content": msg.content}


def _image_data_url(img: Image.Image, *, quality: int = 80) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality), optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"
