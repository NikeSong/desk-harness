import numpy as np

from desk_harness.adapters.embodiment.mock import MockEmbodiment
from desk_harness.skills.runtime import SkillRuntime


def test_assess_reachability_marks_outside_aabb():
    skills = SkillRuntime(
        MockEmbodiment(),
        measure_backend="hybrid",
        robot_cfg={"workspace_xyz": {"x": [0.1, 0.3], "y": [-0.15, 0.15], "z": [0.0, 0.16]}},
    )
    far = skills._assess_reachability(np.array([0.5, 0.0, 0.01]))
    assert far["reachable"] is False
    assert far["in_workspace_aabb"] is False
    assert far["near_workspace_limit"] is True


def test_place_rejects_when_not_holding():
    skills = SkillRuntime(MockEmbodiment(), measure_backend="hybrid")
    out = skills.place("yellow")
    assert out["ok"] is False
    assert out["reason"] == "not_holding"
