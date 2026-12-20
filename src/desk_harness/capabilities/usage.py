"""Per-tool call counts and timestamps. No task rules."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime
from typing import Any


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).isoformat()


class ToolCallLedger:
    """Append-only record of tool invocations for one episode."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._calls: list[dict[str, Any]] = []
        self._by_tool: dict[str, dict[str, Any]] = {}

    def record(
        self,
        name: str,
        *,
        started_at: float,
        duration_s: float,
        ok: bool | None,
        reason: str | None = None,
        executed: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            return self._record_locked(
                name,
                started_at=started_at,
                duration_s=duration_s,
                ok=ok,
                reason=reason,
                executed=executed,
            )

    def _record_locked(
        self,
        name: str,
        *,
        started_at: float,
        duration_s: float,
        ok: bool | None,
        reason: str | None = None,
        executed: bool = True,
    ) -> dict[str, Any]:
        tool = str(name or "unknown")
        stats = self._by_tool.setdefault(
            tool,
            {
                "count": 0,
                "ok": 0,
                "failed": 0,
                "total_duration_s": 0.0,
                "last_called_at": None,
                "last_called_at_iso": None,
                "last_duration_s": None,
                "last_ok": None,
                "last_reason": None,
            },
        )
        stats["count"] += 1
        if ok is True:
            stats["ok"] += 1
        elif ok is False:
            stats["failed"] += 1
        stats["total_duration_s"] = float(stats["total_duration_s"]) + float(duration_s)
        stats["last_called_at"] = float(started_at)
        stats["last_called_at_iso"] = _iso(started_at)
        stats["last_duration_s"] = float(duration_s)
        stats["last_ok"] = ok
        stats["last_reason"] = reason
        entry = {
            "name": tool,
            "index": int(stats["count"]),
            "started_at": float(started_at),
            "started_at_iso": _iso(started_at),
            "ended_at": float(started_at) + float(duration_s),
            "duration_s": round(float(duration_s), 4),
            "ok": ok,
            "reason": reason,
            "executed": bool(executed),
        }
        self._calls.append(entry)
        return dict(entry)

    def snapshot(self, *, recent: int = 12) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked(recent=recent)

    def _snapshot_locked(self, *, recent: int = 12) -> dict[str, Any]:
        by_tool = {}
        for name, stats in self._by_tool.items():
            by_tool[name] = {
                "count": int(stats["count"]),
                "ok": int(stats["ok"]),
                "failed": int(stats["failed"]),
                "total_duration_s": round(float(stats["total_duration_s"]), 4),
                "last_called_at": stats["last_called_at"],
                "last_called_at_iso": stats["last_called_at_iso"],
                "last_duration_s": None
                if stats["last_duration_s"] is None
                else round(float(stats["last_duration_s"]), 4),
                "last_ok": stats["last_ok"],
                "last_reason": stats["last_reason"],
            }
        n = max(0, int(recent))
        return {
            "total_calls": len(self._calls),
            "by_tool": by_tool,
            "recent": [dict(item) for item in self._calls[-n:]],
        }


def now() -> float:
    return time.time()
