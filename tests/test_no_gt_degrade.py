"""Harness must not invent success from scene GT or a scripted task."""

from __future__ import annotations

import json
from pathlib import Path

from desk_harness.adapters.embodiment.mock import MockEmbodiment
from desk_harness.adapters.model.rule import RuleAdapter
from desk_harness.loop import run_episode
from desk_harness.session_log import SessionLog
from desk_harness.skills.runtime import SkillRuntime


def test_rule_has_no_scripted_task(tmp_path: Path):
    log_path = tmp_path / "freeform.jsonl"
    log = SessionLog(log_path)
    emb = MockEmbodiment()
    model = RuleAdapter({})
    result = run_episode(
        embodiment=emb,
        model=model,
        log=log,
        mode="harness",
        task="world",
        seed=0,
        max_steps=50,
        max_agent_turns=6,
        measure_backend="hybrid",
        enable_ik=True,
        control_hz=30,
        provider_name="rule",
        attach_images=False,
        instruction_override="do something",
    )
    log.close()
    assert result.success is False
    assert result.agent_believes_success is False
    events = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    tools = [e for e in events if e["kind"] == "tool.result"]
    names = [e["name"] for e in tools]
    assert "place" not in names
    assert "done" in names
    done = next(e for e in tools if e["name"] == "done")
    assert "not_supported" in str(done["result"].get("reason") or "")


def test_instruction_kind_unknown_is_freeform():
    skills = SkillRuntime(MockEmbodiment(), task_hint="随便做点什么")
    assert skills._instruction_kind() == "freeform"


def test_place_does_not_set_belief_from_scene_gt():
    emb = MockEmbodiment()
    skills = SkillRuntime(emb, task_hint="move the object", measure_backend="hybrid")
    skills.holding = "object"
    skills.success = True
    skills.last_info = {"is_success": True}
    skills._resolve_xyz = lambda *a, **k: {  # type: ignore[method-assign]
        "ok": True,
        "xyz": [0.2, 0.1, 0.03],
        "source": "test",
    }
    skills._assess_reachability = lambda xyz: {"reachable": True}  # type: ignore[method-assign]
    skills._run_place_only = lambda xyz: None  # type: ignore[method-assign]
    skills._settle_after_place = lambda seconds=1.2: {  # type: ignore[method-assign]
        "ok": True,
        "steps": 0,
        "is_success": True,
        "skipped": "already_done",
    }
    out = skills.place(query="object")
    assert out["ok"] is True
    assert out["settled"]["is_success"] is True
    assert skills.agent_believes_success is False


def test_track_ignores_success_termination():
    skills = SkillRuntime(MockEmbodiment(), measure_backend="hybrid")
    skills._track({"is_success": True}, term=True, trunc=False)
    assert skills.success is True
    assert skills.terminated is False


def test_verify_task_has_no_builtin_scorer():
    skills = SkillRuntime(MockEmbodiment(), task_hint="arrange the objects", measure_backend="hybrid")
    out = skills.verify_task()
    assert out["success"] is False
    assert out["reason"] == "no_builtin_task_scorer"
