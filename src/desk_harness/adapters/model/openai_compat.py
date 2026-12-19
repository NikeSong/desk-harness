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
        self.stream = bool(cfg.get("stream", True))
        self._client: httpx.Client | None = None

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=httpx.Timeout(self.timeout_s, connect=30.0), http2=False)
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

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
        if self.stream:
            body["stream"] = True

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                if self.stream:
                    try:
                        data = _read_stream(self._http(), url, headers, body)
                    except RuntimeError as exc:
                        if "HTTP 400" not in str(exc) and "HTTP 404" not in str(exc):
                            raise
                        self.stream = False
                        body.pop("stream", None)
                        resp = self._http().post(url, headers=headers, json=body)
                        if resp.status_code >= 400:
                            raise RuntimeError(f"LLM HTTP {resp.status_code}: {resp.text[:800]}")
                        data = resp.json()
                else:
                    resp = self._http().post(url, headers=headers, json=body)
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


def _read_stream(client: httpx.Client, url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
    """Assemble an OpenAI-style SSE stream into one chat completion payload."""
    text_parts: list[str] = []
    tool_acc: dict[int, dict[str, Any]] = {}
    with client.stream("POST", url, headers=headers, json=body) as resp:
        if resp.status_code in {408, 409, 425, 429, 500, 502, 503, 504}:
            raise httpx.HTTPStatusError(
                f"retryable HTTP {resp.status_code}",
                request=resp.request,
                response=resp,
            )
        if resp.status_code >= 400:
            raise RuntimeError(f"LLM HTTP {resp.status_code}: {resp.read()[:800]!r}")
        for line in resp.iter_lines():
            if not line:
                continue
            if line.startswith("data:"):
                line = line[5:].strip()
            if line == "[DONE]":
                break
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                continue
            choice = (chunk.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            if delta.get("content"):
                text_parts.append(str(delta["content"]))
            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index") or 0)
                slot = tool_acc.setdefault(idx, {"id": "", "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] = fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
    tool_calls = [tool_acc[i] for i in sorted(tool_acc)]
    return {
        "choices": [
            {
                "message": {
                    "content": "".join(text_parts) or None,
                    "tool_calls": tool_calls,
                }
            }
        ]
    }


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
                    "Describe objects from THIS image with a short query. Do not click pixels."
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
