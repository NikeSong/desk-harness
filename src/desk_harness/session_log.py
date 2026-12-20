from __future__ import annotations

import json
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

EmitListener = Callable[[dict[str, Any]], None]


def create_run_dir(parent: Path, name: str) -> Path:
    """Reserve a fresh log directory even for runs started in the same second."""
    directory = parent / name
    try:
        directory.mkdir(parents=True)
    except FileExistsError:
        return Path(tempfile.mkdtemp(prefix=f"{name}_", dir=parent))
    return directory


class SessionLog:
    """Append-only event log. Model-visible content must be logged (dsh / R²SI discipline)."""

    def __init__(self, path: Path, *, listeners: list[EmitListener] | None = None):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")
        self.events: list[dict[str, Any]] = []
        self._listeners: list[EmitListener] = list(listeners or [])
        self._lock = threading.Lock()

    def add_listener(self, listener: EmitListener) -> None:
        self._listeners.append(listener)

    def emit(self, kind: str, **payload: Any) -> None:
        event = {"ts": time.time(), "kind": kind, **payload}
        with self._lock:
            self.events.append(event)
            self._fh.write(json.dumps(event, ensure_ascii=False, default=_json_default) + "\n")
            self._fh.flush()
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener(event)
            except Exception:  # noqa: BLE001 — UI listeners must not break the episode
                pass

    def close(self) -> None:
        self._fh.close()

    def model_requests(self) -> list[dict[str, Any]]:
        return [e for e in self.events if e["kind"] == "model.request"]


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)
