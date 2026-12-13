import json
import sys
from dataclasses import fields

import pytest
import yaml

from lerobot_env_so101.config import (
    ArtifactConfig,
    PolicyConfig,
    RecordingConfig,
    RunConfig,
    SimConfig,
    load_config,
)
from lerobot_env_so101.runner import run


def test_artifact_defaults_are_report_only():
    cfg = RunConfig()
    assert cfg.artifacts.reports
    assert not cfg.artifacts.episode_metadata
    assert not cfg.artifacts.scene_xml
    assert not cfg.artifacts.transitions
    assert not cfg.video


def test_artifact_flags_validate_and_load(tmp_path):
    path = tmp_path / "template.yaml"
    path.write_text(
        "artifacts: {reports: false, episode_metadata: true, scene_xml: true, transitions: true}\n"
        "video: true\n"
    )
    cfg = load_config(path)
    assert cfg.artifacts == ArtifactConfig(False, True, True, True)
    with pytest.raises(ValueError):
        load_config(overrides={"artifacts": {"reports": "yes"}})


def test_commented_template_covers_run_config_fields():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "configs/template.yaml"
    document = yaml.safe_load(path.read_text())
    assert set(document) == {item.name for item in fields(RunConfig)}
    for key, cls in (
        ("artifacts", ArtifactConfig),
        ("sim", SimConfig),
        ("policy", PolicyConfig),
        ("recording", RecordingConfig),
    ):
        assert set(document[key]) == {item.name for item in fields(cls)}
    cfg = load_config(path)
    assert cfg.tasks == ["stack_blue_on_red"]
    assert not cfg.video


def test_reports_only_do_not_create_episode_artifacts(tmp_path):
    cfg = RunConfig(
        tasks=["place_red_in_plate"],
        episodes=1,
        output=str(tmp_path),
        video=False,
        sim=SimConfig(images=False, width=32, height=32, episode_seconds=0.1),
    )
    output, report = run(cfg)
    assert output is not None
    assert report["episodes"][0]["error"] is None
    assert (output / "results.json").is_file()
    assert not list(output.glob("place_red_in_plate/**"))


def test_all_artifacts_disabled_leave_no_output_directory(tmp_path):
    cfg = RunConfig(
        tasks=["place_red_in_plate"],
        episodes=1,
        output=str(tmp_path),
        video=False,
        artifacts=ArtifactConfig(reports=False),
        sim=SimConfig(images=False, width=32, height=32, episode_seconds=0.1),
    )
    output, report = run(cfg)
    assert output is None
    assert report["episodes"][0]["error"] is None
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("artifacts", "video", "expected"),
    [
        (ArtifactConfig(False, True), False, {"metadata.json", "summary.json"}),
        (ArtifactConfig(False, False, True), False, {"scene.xml"}),
        (ArtifactConfig(False, False, False, True), False, {"transitions.jsonl"}),
        (ArtifactConfig(False), True, {"overview.mp4", "front.mp4", "wrist.mp4"}),
    ],
)
def test_each_episode_artifact_is_independent(tmp_path, artifacts, video, expected):
    cfg = RunConfig(
        tasks=["place_red_in_plate"],
        episodes=1,
        output=str(tmp_path),
        artifacts=artifacts,
        video=video,
        sim=SimConfig(width=32, height=32, episode_seconds=1 / 30, images=video),
    )
    output, report = run(cfg)
    assert output is not None
    assert report["episodes"][0]["error"] is None
    episode = output / "place_red_in_plate" / "seed_000000"
    assert {path.name for path in episode.iterdir()} == expected
    assert not (output / "results.json").exists()


def test_replay_explains_missing_files(tmp_path):
    from lerobot_env_so101.cli import replay

    cfg = RunConfig(video=False, sim=SimConfig(images=False, width=32, height=32))
    with pytest.raises(ValueError, match="metadata.json.*transitions.jsonl"):
        replay(tmp_path, cfg)


@pytest.mark.parametrize(
    ("command", "yaml_video", "flag", "expected"),
    [
        ("eval", None, None, False),
        ("eval", True, None, True),
        ("eval", True, "--no-video", False),
        ("eval", False, "--video", True),
        ("replay", None, None, True),
        ("replay", False, None, False),
        ("replay", True, "--no-video", False),
    ],
)
def test_cli_video_precedence(tmp_path, monkeypatch, capsys, command, yaml_video, flag, expected):
    from lerobot_env_so101 import cli

    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump({} if yaml_video is None else {"video": yaml_video}))
    seen = []

    def evaluate(cfg):
        seen.append(cfg.video)
        return None, {"per_task": {}, "episodes": []}

    monkeypatch.setattr("lerobot_env_so101.runner.run", evaluate)
    monkeypatch.setattr(cli, "replay", lambda directory, cfg: seen.append(cfg.video))
    args = ["so101-bench", command, "--config", str(path), "--episode-dir", str(tmp_path)]
    if flag:
        args.append(flag)
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    cli.main()
    assert seen == [expected]
    if command == "eval":
        assert json.loads(capsys.readouterr().out)["output"] is None


@pytest.mark.parametrize("reports", [False, True])
def test_model_startup_error_obeys_report_switch(tmp_path, monkeypatch, reports):
    def fail(*args):
        raise RuntimeError("Model unavailable")

    monkeypatch.setattr("lerobot_env_so101.runner.PolicyWorker", fail)
    cfg = RunConfig(output=str(tmp_path / "outputs"), artifacts=ArtifactConfig(reports=reports))
    cfg.policy.backend = "local"
    with pytest.raises(RuntimeError, match="Model unavailable"):
        run(cfg)
    if reports:
        errors = list((tmp_path / "outputs").glob("*/error.json"))
        assert len(errors) == 1
        assert json.loads(errors[0].read_text())["message"] == "Model unavailable"
    else:
        assert not (tmp_path / "outputs").exists()
