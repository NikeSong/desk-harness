"""Harness must not invent success from scene GT or unmatched rule defaults."""

from __future__ import annotations

import json
from pathlib import Path

from desk_harness.adapters.embodiment.mock import MockEmbodiment
from desk_harness.adapters.model.rule import RuleAdapter
from desk_harness.loop import run_episode
from desk_harness.session_log import SessionLog
from desk_harness.skills.runtime import SkillRuntime


def test_rule_refuses_freeform_line_shape(tmp_path: Path):
    log_path = tmp_path / "freeform.jsonl"
    log = SessionLog(log_path)
    emb = MockEmbodiment()
    model = RuleAdapter({})
    result = run_episode(
        embodiment=emb,
        model=model,
        log=log,
        mode="harness",
        task="place_red_in_plate",
        seed=0,
        max_steps=50,
        max_agent_turns=6,
        measure_backend="hybrid",
        enable_ik=True,
        control_hz=30,
        provider_name="rule",
        attach_images=False,
        instruction_override="把方块摆成一字形状",
    )
    log.close()
    assert result.success is False
    assert result.agent_believes_success is False
    events = [json.loads(l) for l in log_path.read_text().splitlines() if l.strip()]
    tools = [e for e in events if e["kind"] == "tool.result"]
    names = [e["name"] for e in tools]
    assert "place" not in names
    assert "done" in names
    done = next(e for e in tools if e["name"] == "done")
    assert "freeform" in str(done["result"].get("reason") or "") or "not_supported" in str(
        done["result"].get("reason") or ""
    )


def test_rule_still_runs_explicit_red_in_plate(tmp_path: Path):
    model = RuleAdapter({})
    model.reset_episode("Pick up the red cube and place it in the plate.")
    assert model._unsupported is False
    assert model._target == "red"
    assert model._base == "plate"


def test_instruction_kind_unknown_is_freeform_not_place():
    skills = SkillRuntime(MockEmbodiment(), task_hint="随便做点什么")
    assert skills._instruction_kind() == "freeform"


def test_place_does_not_set_belief_from_scene_gt():
    emb = MockEmbodiment()
    skills = SkillRuntime(emb, task_hint="把方块摆成一字形状", measure_backend="hybrid")
    skills.holding = "red"
    skills.success = True  # scene scoreboard bit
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
    out = skills.place(query="plate")
    assert out["ok"] is True
    assert out["settled"]["is_success"] is True
    assert skills.agent_believes_success is False


def test_track_ignores_success_termination():
    skills = SkillRuntime(MockEmbodiment(), measure_backend="hybrid")
    skills._track({"is_success": True}, term=True, trunc=False)
    assert skills.success is True
    assert skills.terminated is False


def test_freeform_line_verify_rejects_clump():
    skills = SkillRuntime(MockEmbodiment(), task_hint="把方块排成一条线", measure_backend="hybrid")
    # Three cubes almost on top of each other — not a line.
    skills._cube_xy_samples = lambda: [  # type: ignore[method-assign]
        ("red", [0.20, 0.00]),
        ("blue", [0.21, 0.01]),
        ("green", [0.205, -0.005]),
    ]
    out = skills.verify_task()
    assert out["success"] is False
    assert out["kind"] == "freeform_line"
    assert skills.agent_believes_success is False


def test_freeform_line_verify_accepts_collinear():
    skills = SkillRuntime(MockEmbodiment(), task_hint="把方块排成一条线", measure_backend="hybrid")
    skills._cube_xy_samples = lambda: [  # type: ignore[method-assign]
        ("red", [0.14, 0.00]),
        ("blue", [0.20, 0.00]),
        ("green", [0.26, 0.00]),
    ]
    out = skills.verify_task()
    assert out["success"] is True
    assert skills.agent_believes_success is True


def test_freeform_done_without_verify_is_failure():
    skills = SkillRuntime(MockEmbodiment(), task_hint="把方块排成一条线", measure_backend="hybrid")
    out = skills.done(reason="看起来行了")
    assert out["success"] is False
    assert skills.agent_believes_success is False


def test_rule_refuses_line_instruction():
    model = RuleAdapter({})
    model.reset_episode("把方块排成一条线")
    assert model._unsupported is True


def test_freeform_s_verify_rejects_line():
    skills = SkillRuntime(MockEmbodiment(), task_hint="把方块摆成S", measure_backend="hybrid")
    skills._cube_xy_samples = lambda: [  # type: ignore[method-assign]
        ("red", [0.14, 0.0]),
        ("blue", [0.18, 0.0]),
        ("green", [0.22, 0.0]),
        ("yellow", [0.26, 0.0]),
    ]
    out = skills.verify_task()
    assert out["kind"] == "freeform_s"
    assert out["success"] is False


def test_freeform_s_verify_accepts_curve():
    skills = SkillRuntime(MockEmbodiment(), task_hint="把方块摆成S", measure_backend="hybrid")
    skills._cube_xy_samples = lambda: [  # type: ignore[method-assign]
        ("red", [0.14, 0.06]),
        ("blue", [0.18, 0.02]),
        ("green", [0.22, -0.02]),
        ("yellow", [0.26, 0.05]),
    ]
    out = skills.verify_task()
    assert out["kind"] == "freeform_s"
    assert out["success"] is True
    assert skills.agent_believes_success is True
