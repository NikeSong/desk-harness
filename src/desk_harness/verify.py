from __future__ import annotations

from typing import Any


def episode_success(info: dict[str, Any] | None, skills_success: bool = False) -> bool:
    info = info or {}
    if bool(info.get("is_success")):
        return True
    return bool(skills_success)


def assert_no_false_success(reported_ok: bool, predicate_ok: bool) -> None:
    """ACCEPTANCE P0.4: cannot report success when verify predicate fails."""
    if reported_ok and not predicate_ok:
        raise AssertionError("false_success: reported ok but verify predicate failed")
