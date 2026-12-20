"""实时相机帧缓冲：同线程跟 step 采样，供 MJPEG 推流。"""

from __future__ import annotations

import io
import threading
import time
from typing import Any

import numpy as np


class FrameStore:
    def __init__(self, *, max_side: int = 640, quality: int = 70, min_interval_s: float = 1 / 30):
        self.max_side = max_side
        self.quality = quality
        self.min_interval_s = min_interval_s
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._jpegs: dict[str, bytes] = {}
        self._seq = 0
        self._last_encode_at = 0.0

    def clear(self) -> None:
        with self._cond:
            self._jpegs.clear()
            self._seq += 1
            self._last_encode_at = 0.0
            self._cond.notify_all()

    def cameras(self) -> list[str]:
        with self._lock:
            return sorted(self._jpegs.keys())

    def get_jpeg(self, name: str) -> bytes | None:
        with self._lock:
            return self._jpegs.get(name)

    def snapshot_data_urls(self) -> dict[str, str]:
        import base64

        with self._lock:
            items = dict(self._jpegs)
        out: dict[str, str] = {}
        for k, raw in items.items():
            out[k] = "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
        return out

    def update_pixels(self, pixels: dict[str, Any] | None, *, force: bool = False) -> bool:
        """Encode JPEG off the condition lock so MJPEG wait_jpeg cannot stall get_obs/reopen."""
        if not pixels:
            return False
        now = time.monotonic()
        # Short try — never block MuJoCo path waiting on MJPEG consumers.
        if not self._cond.acquire(timeout=0.05):
            return False
        try:
            if not force and (now - self._last_encode_at) < self.min_interval_s:
                return False
            items = [(str(name), arr) for name, arr in pixels.items()]
        finally:
            self._cond.release()

        encoded: dict[str, bytes] = {}
        try:
            for name, arr in items:
                jpeg = _encode_jpeg(arr, max_side=self.max_side, quality=self.quality)
                if jpeg:
                    encoded[name] = jpeg
        except Exception:  # noqa: BLE001
            return False
        if not encoded:
            return False

        if not self._cond.acquire(timeout=0.05):
            return False
        try:
            self._jpegs.update(encoded)
            self._seq += 1
            self._last_encode_at = time.monotonic()
            self._cond.notify_all()
            return True
        finally:
            self._cond.release()

    def wait_jpeg(self, name: str, *, after_seq: int = 0, timeout: float = 1.0) -> tuple[bytes | None, int]:
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                jpeg = self._jpegs.get(name)
                seq = self._seq
                if jpeg is not None and seq > after_seq:
                    return jpeg, seq
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return jpeg, seq
                self._cond.wait(timeout=remaining)


class LiveEmbodiment:
    """透传 Embodiment，在 reset/step 后把相机帧写入 FrameStore（不额外渲染）。"""

    def __init__(
        self,
        inner: Any,
        store: FrameStore,
        gate: Any | None = None,
        sim_lock: threading.RLock | threading.Lock | None = None,
    ):
        self._inner = inner
        self._store = store
        self._gate = gate
        self._sim_lock = sim_lock

    @property
    def name(self) -> str:
        return getattr(self._inner, "name", "live")

    def __getattr__(self, item: str) -> Any:
        attr = getattr(self._inner, item)
        if not callable(attr):
            return attr

        def locked(*args: Any, **kwargs: Any) -> Any:
            return self._with_sim(lambda: attr(*args, **kwargs))

        locked.__name__ = getattr(attr, "__name__", item)
        try:
            import inspect

            locked.__signature__ = inspect.signature(attr)  # type: ignore[attr-defined]
        except (TypeError, ValueError):
            pass
        return locked

    def _with_sim(self, fn: Any) -> Any:
        if self._sim_lock is None:
            return fn()
        with self._sim_lock:
            return fn()

    def reset(self, *, seed: int | None = None) -> dict[str, Any]:
        if self._gate is not None:
            self._gate.check()

        def _do() -> dict[str, Any]:
            obs = self._inner.reset(seed=seed)
            self._store.update_pixels(obs.get("pixels"), force=True)
            return obs

        return self._with_sim(_do)

    def reopen_episode(self) -> dict[str, Any]:
        if self._gate is not None:
            self._gate.check()

        def _do() -> dict[str, Any]:
            if hasattr(self._inner, "reopen_episode"):
                obs = self._inner.reopen_episode()
            else:
                obs = self._inner.get_obs()
            # force but FrameStore encode is off-lock / timed — never stall reopen.
            self._store.update_pixels(obs.get("pixels"), force=True)
            return obs

        return self._with_sim(_do)

    def get_obs(self) -> dict[str, Any]:
        if self._gate is not None:
            self._gate.check()

        def _do() -> dict[str, Any]:
            obs = self._inner.get_obs()
            self._store.update_pixels(obs.get("pixels"))
            return obs

        return self._with_sim(_do)

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        if self._gate is not None:
            self._gate.check()

        def _do() -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
            obs, reward, term, trunc, info = self._inner.step(action)
            self._store.update_pixels(obs.get("pixels"))
            return obs, reward, term, trunc, info

        return self._with_sim(_do)

    def close(self) -> None:
        def _do() -> None:
            self._inner.close()

        return self._with_sim(_do)


class ControlledModel:
    """在模型请求前后检查暂停/停止。"""

    def __init__(self, inner: Any, gate: Any):
        self._inner = inner
        self._gate = gate

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)

    def complete(self, *args: Any, **kwargs: Any) -> Any:
        self._gate.check()
        result = self._inner.complete(*args, **kwargs)
        self._gate.check()
        return result


def _encode_jpeg(arr: Any, *, max_side: int, quality: int) -> bytes | None:
    try:
        from PIL import Image
    except ImportError:
        return None
    a = np.asarray(arr)
    if a.ndim != 3 or a.shape[2] < 3:
        return None
    a = np.ascontiguousarray(a[:, :, :3])
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    img = Image.fromarray(a)
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=False)
    return buf.getvalue()
