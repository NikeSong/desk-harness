import json
from pathlib import Path
from types import SimpleNamespace

from desk_harness import cli
from desk_harness.adapters.embodiment.mock import MockEmbodiment
from desk_harness.adapters.model.rule import RuleAdapter
from desk_harness.loop import SYSTEM_PROMPT, _format_session_history, run_episode
from desk_harness.session_log import SessionLog


def test_same_second_evaluations_keep_separate_logs(tmp_path: Path, monkeypatch):
    config = {
        "root": tmp_path,
        "robot": {"adapter": "mock"},
        "provider": {"name": "rule"},
        "run": {"task": "mock", "measure_backend": "hybrid", "max_agent_turns": 1},
    }
    monkeypatch.setattr(cli, "load_run_config", lambda path: config)
    monkeypatch.setattr(cli, "time", SimpleNamespace(strftime=lambda fmt: "20260101_120000"))

    assert cli.main(["--no-images"]) == 0
    runs = tmp_path / "runs"
    first = runs / "20260101_120000" / "harness_seed0.jsonl"
    original = first.read_bytes()
    assert cli.main(["--no-images"]) == 0

    assert first.read_bytes() == original
    assert len(list(runs.glob("*/harness_seed0.jsonl"))) == 2
    assert len(list(runs.glob("*/summary.json"))) == 2


def test_session_log_replay_model_requests(tmp_path: Path):
    log_path = tmp_path / "ep.jsonl"
    log = SessionLog(log_path)
    emb = MockEmbodiment()
    model = RuleAdapter({})
    run_episode(
        embodiment=emb,
        model=model,
        log=log,
        mode="harness",
        task="mock",
        seed=0,
        max_steps=50,
        max_agent_turns=6,
        measure_backend="hybrid",
        enable_ik=True,
        control_hz=30,
        provider_name="rule",
        attach_images=False,
        instruction_override="Pick up the red cube and place it in the plate.",
    )
    log.close()
    events = [json.loads(l) for l in log_path.read_text().splitlines() if l.strip()]
    reqs = [e for e in events if e["kind"] == "model.request"]
    assert reqs, "expected model.request events for replay"
    assert "messages" in reqs[0]
    assert any(m.get("role") == "system" for m in reqs[0]["messages"])


def test_format_session_history_truncates():
    text = _format_session_history(
        [
            {
                "instruction": "x" * 200,
                "success": True,
                "reason": "ok",
            }
        ]
    )
    assert "Prior session turns" in text
    assert "success=True" in text
    assert len(text) < 400


def test_system_prompt_mentions_place_at_and_push():
    assert "place_at" in SYSTEM_PROMPT
    assert "push" in SYSTEM_PROMPT


def test_session_history_injected_into_model_request(tmp_path: Path):
    log_path = tmp_path / "ep_hist.jsonl"
    log = SessionLog(log_path)
    emb = MockEmbodiment()
    model = RuleAdapter({})
    run_episode(
        embodiment=emb,
        model=model,
        log=log,
        mode="harness",
        task="mock",
        seed=0,
        max_steps=50,
        max_agent_turns=2,
        measure_backend="hybrid",
        enable_ik=True,
        control_hz=30,
        provider_name="rule",
        attach_images=False,
        instruction_override="Pick up the red cube and place it in the plate.",
        session_history=[
            {
                "instruction": "nudge the blue cube",
                "success": False,
                "reason": "unreachable",
            }
        ],
    )
    log.close()
    events = [json.loads(l) for l in log_path.read_text().splitlines() if l.strip()]
    reqs = [e for e in events if e["kind"] == "model.request"]
    assert reqs
    user_blobs = [
        m.get("content", "")
        for m in reqs[0]["messages"]
        if m.get("role") == "user" and isinstance(m.get("content"), str)
    ]
    joined = "\n".join(user_blobs)
    assert "Prior session turns" in joined
    assert "nudge the blue cube" in joined
