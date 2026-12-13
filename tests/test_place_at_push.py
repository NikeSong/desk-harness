"""Lightweight unit tests for place_at / push argument gating (mock embodiment)."""

from __future__ import annotations

import numpy as np

from desk_harness.adapters.embodiment.mock import MockEmbodiment
from desk_harness.skills.runtime import SkillRuntime


def _skills(**kwargs) -> SkillRuntime:
    return SkillRuntime(
        MockEmbodiment(),
        measure_backend="hybrid",
        robot_cfg={
            "workspace_xyz": {
                "x": [0.10, 0.30],
                "y": [-0.15, 0.15],
                "z": [0.0, 0.16],
            }
        },
        **kwargs,
    )


def test_place_at_rejects_when_not_holding():
    skills = _skills()
    out = skills.dispatch("place_at", {"xy_m": [0.2, 0.0]})
    assert out["ok"] is False
    assert out["reason"] == "not_holding"


def test_place_at_rejects_missing_target():
    skills = _skills()
    skills.holding = "red"
    out = skills.dispatch("place_at", {})
    assert out["ok"] is False
    assert "bad_tool_args" in out["reason"]


def test_place_at_clamps_far_xy(monkeypatch):
    skills = _skills()
    skills.holding = "red"
    monkeypatch.setattr(skills, "_run_place_only", lambda _xyz: None)
    monkeypatch.setattr(
        skills, "_settle_after_place", lambda seconds=0.8: {"ok": True, "steps": 0, "is_success": False}
    )
    out = skills.dispatch("place_at", {"xy_m": [0.9, 0.0]})
    # Far xy is pulled into workspace rather than hard-failing once.
    assert out["ok"] is True
    assert out.get("clamped_from") is not None
    assert 0.10 <= out["xyz"][0] <= 0.30


def test_place_at_unreachable_when_clamp_fails(monkeypatch):
    skills = _skills()
    skills.holding = "red"
    monkeypatch.setattr(skills, "_clamp_place_xy", lambda *a, **k: None)
    monkeypatch.setattr(
        skills,
        "_assess_reachability",
        lambda xyz: {"reachable": False, "xyz": list(np.asarray(xyz, dtype=float))},
    )
    out = skills.dispatch("place_at", {"xy_m": [0.9, 0.0]})
    assert out["ok"] is False
    assert out["reason"] == "unreachable"


def test_plan_stores_thought():
    skills = _skills()
    out = skills.dispatch("plan", {"thought": "pick red then place_at near center"})
    assert out["ok"] is True
    assert "red" in out["thought"]


def test_place_at_ok_clears_holding(monkeypatch):
    skills = _skills()
    skills.holding = "red"

    def _noop_place(_xyz):
        return None

    def _noop_settle(seconds=0.8):
        return {"ok": True, "steps": 0, "is_success": False}

    monkeypatch.setattr(skills, "_run_place_only", _noop_place)
    monkeypatch.setattr(skills, "_settle_after_place", _noop_settle)
    monkeypatch.setattr(
        skills,
        "_assess_reachability",
        lambda xyz: {"reachable": True, "xyz": list(np.asarray(xyz, dtype=float))},
    )
    out = skills.dispatch("place_at", {"xy_m": [0.2, 0.05], "z_m": 0.03})
    assert out["ok"] is True
    assert out["placed"] == "red"
    assert skills.holding is None
    assert abs(out["xyz"][0] - 0.2) < 1e-6


def test_push_rejects_missing_delta():
    skills = _skills()
    out = skills.dispatch("push", {"query": "red"})
    assert out["ok"] is False
    assert "bad_tool_args" in out["reason"]


def test_push_clamps_delta_and_skips_motion_on_unreachable_locate(monkeypatch):
    skills = _skills()

    def _fake_resolve(query, **kwargs):
        return {"ok": True, "xyz": [0.2, 0.0, 0.012], "source": "mock"}

    monkeypatch.setattr(skills, "_resolve_xyz", _fake_resolve)
    monkeypatch.setattr(
        skills,
        "_assess_reachability",
        lambda xyz: {"reachable": False, "xyz": list(np.asarray(xyz, dtype=float))},
    )
    out = skills.dispatch("push", {"query": "red", "delta_xy_m": [0.2, 0.0]})
    assert out["ok"] is False
    assert out["reason"] == "unreachable"
    # Clamp applied before reachability check.
    assert abs(out["delta_applied"][0]) <= 0.06 + 1e-9


def test_push_ok_does_not_set_holding(monkeypatch):
    skills = _skills()
    skills.holding = None

    def _fake_resolve(query, **kwargs):
        return {"ok": True, "xyz": [0.2, 0.0, 0.012], "source": "mock"}

    monkeypatch.setattr(skills, "_resolve_xyz", _fake_resolve)
    monkeypatch.setattr(
        skills,
        "_assess_reachability",
        lambda xyz: {"reachable": True, "xyz": list(np.asarray(xyz, dtype=float))},
    )
    monkeypatch.setattr(skills, "_run_push", lambda *a, **k: None)
    out = skills.dispatch("push", {"query": "red", "direction_xy": [0.03, 0.0]})
    assert out["ok"] is True
    assert skills.holding is None
    assert out["holding"] is None
    assert abs(out["delta_applied"][0] - 0.03) < 1e-6
