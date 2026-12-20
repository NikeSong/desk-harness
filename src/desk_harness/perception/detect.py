"""Open-vocabulary detection via Roboflow YOLO-World. No object catalog."""

from __future__ import annotations

import base64
import io
import os
import threading
import time
from typing import Any, Protocol

import httpx
import numpy as np
from PIL import Image


class Detector(Protocol):
    def detect(self, image: np.ndarray, prompts: list[str]) -> dict[str, Any]:
        ...


def _as_rgb(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def encode_jpeg_b64(image: np.ndarray, *, quality: int = 90) -> str:
    img = Image.fromarray(_as_rgb(image), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def prediction_to_detection(pred: dict[str, Any]) -> dict[str, Any] | None:
    """Roboflow box is center-xywh. Convert to top-left xywh plus center pixel."""
    try:
        cx = float(pred["x"])
        cy = float(pred["y"])
        bw = float(pred["width"])
        bh = float(pred["height"])
    except (KeyError, TypeError, ValueError):
        return None
    if bw <= 0 or bh <= 0:
        return None
    score = float(pred.get("confidence") or pred.get("class_confidence") or 0.0)
    return {
        "class_name": str(pred.get("class_name") or pred.get("class") or ""),
        "confidence": score,
        "center_uv": [cx, cy],
        "box_xywh": [cx - bw / 2.0, cy - bh / 2.0, bw, bh],
    }


class YoloWorldClient:
    """HTTP client for Roboflow Serverless YOLO-World."""

    def __init__(self, cfg: dict[str, Any] | None = None):
        cfg = dict(cfg or {})
        self.api_url = str(cfg.get("api_url") or "https://serverless.roboflow.com").rstrip("/")
        key_env = str(cfg.get("api_key_env") or "ROBOFLOW_API_KEY")
        if "api_key" in cfg:
            self.api_key = str(cfg.get("api_key") or "").strip()
        else:
            if not os.environ.get(key_env):
                from desk_harness.config_loader import load_local_env

                load_local_env()
            self.api_key = str(os.environ.get(key_env) or "").strip()
        self.version = str(cfg.get("version") or "v2-s")
        self.confidence = float(cfg.get("confidence") if cfg.get("confidence") is not None else 0.05)
        self.timeout_s = float(cfg.get("timeout_s") or 30.0)
        self._transport = cfg.get("transport")
        # Independent locate calls may overlap. Retries still cover a busy detector.
        self._max_concurrency = max(1, int(cfg.get("max_concurrency") or 8))
        self._slots = threading.BoundedSemaphore(self._max_concurrency)
        self._lock = threading.Lock()
        self._client: httpx.Client | None = None

    def _http(self) -> httpx.Client:
        with self._lock:
            if self._client is None:
                self._client = httpx.Client(timeout=self.timeout_s, transport=self._transport)
            return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def detect(self, image: np.ndarray, prompts: list[str]) -> dict[str, Any]:
        arr = np.asarray(image)
        h, w = int(arr.shape[0]), int(arr.shape[1])
        texts = [str(p).strip() for p in prompts if str(p).strip()]
        if not texts:
            return {"ok": False, "reason": "empty_query", "image_wh": [w, h]}
        if not self.api_key:
            return {
                "ok": False,
                "reason": "roboflow_api_key_missing",
                "image_wh": [w, h],
                "hint": "Set ROBOFLOW_API_KEY after creating a Roboflow account.",
            }
        payload = {
            "image": {"type": "base64", "value": encode_jpeg_b64(arr)},
            "text": texts,
            "yolo_world_version_id": self.version,
            "confidence": self.confidence,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        url = f"{self.api_url}/yolo_world/infer"
        resp = None
        last_error: dict[str, Any] | None = None
        # Several locate calls can ask together. A short retry covers 404 or 429.
        with self._slots:
            for attempt in range(4):
                try:
                    resp = self._http().post(url, json=payload, headers=headers)
                except httpx.TimeoutException:
                    last_error = {"ok": False, "reason": "detector_timeout", "image_wh": [w, h]}
                    resp = None
                except httpx.HTTPError as exc:
                    last_error = {
                        "ok": False,
                        "reason": "detector_http_error",
                        "error": str(exc),
                        "image_wh": [w, h],
                    }
                    resp = None
                if resp is not None and resp.status_code < 400:
                    break
                if resp is not None and resp.status_code in {401, 402}:
                    break
                if attempt < 3:
                    time.sleep(0.4 * (attempt + 1))
        if resp is None:
            return last_error or {"ok": False, "reason": "detector_http_error", "image_wh": [w, h]}

        if resp.status_code == 401:
            return {"ok": False, "reason": "roboflow_unauthorized", "image_wh": [w, h]}
        if resp.status_code == 402:
            return {"ok": False, "reason": "roboflow_payment_required", "image_wh": [w, h]}
        if resp.status_code == 429:
            return {"ok": False, "reason": "roboflow_rate_limited", "image_wh": [w, h]}
        if resp.status_code >= 400:
            return {
                "ok": False,
                "reason": "detector_http_status",
                "status": int(resp.status_code),
                "image_wh": [w, h],
            }
        try:
            body = resp.json()
        except ValueError:
            return {"ok": False, "reason": "detector_bad_json", "image_wh": [w, h]}
        if isinstance(body, list):
            body = body[0] if body else {}
        preds = body.get("predictions") if isinstance(body, dict) else None
        detections: list[dict[str, Any]] = []
        for pred in preds or []:
            if not isinstance(pred, dict):
                continue
            det = prediction_to_detection(pred)
            if det is not None:
                detections.append(det)
        detections.sort(key=lambda d: float(d["confidence"]), reverse=True)
        return {
            "ok": True,
            "detections": detections,
            "image_wh": [w, h],
            "model": self.version,
            "prompts": texts,
            "source": "yolo_world",
        }


def build_detector(cfg: dict[str, Any] | None = None) -> Detector:
    """Prefer a local YOLO-World runtime when it is installed; otherwise use the remote client."""
    cfg = dict(cfg or {})
    runtime = str(cfg.get("runtime") or "auto").lower()
    if runtime in {"local", "auto"}:
        from desk_harness.perception.local_yolo import (
            LocalYoloWorldClient,
            local_yolo_available,
        )

        if local_yolo_available():
            return LocalYoloWorldClient(cfg)
        if runtime == "local":
            return LocalYoloWorldClient(cfg)
    return YoloWorldClient(cfg)
