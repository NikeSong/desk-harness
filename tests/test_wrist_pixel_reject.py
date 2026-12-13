from desk_harness.adapters.embodiment.mock import MockEmbodiment
from desk_harness.skills import SkillRuntime


def test_pick_with_camera_wrist_clear_error():
    skills = SkillRuntime(MockEmbodiment(), measure_backend="privileged")
    out = skills.dispatch(
        "pick",
        {"query": "white charger", "camera": "wrist", "pixel_hint": [220, 140]},
    )
    assert out.get("ok") is False
    assert out.get("reason") == "wrist_pixels_forbidden_for_pick"
    assert out.get("reachable") is None
    assert "unreachable" not in str(out.get("reason"))
    assert "FRONT" in str(out.get("note") or "")


def test_pick_with_raised_units_clear_error():
    skills = SkillRuntime(MockEmbodiment(), measure_backend="privileged")
    out = skills.dispatch(
        "pick",
        {"query": "plug", "pixel_units": "raised", "pixel_hint": [100, 80]},
    )
    assert out.get("ok") is False
    assert out.get("reason") == "wrist_pixels_forbidden_for_pick"
    assert out.get("declared_frame") == "raised"


def test_pick_front_still_dispatches():
    skills = SkillRuntime(MockEmbodiment(), measure_backend="privileged")
    out = skills.dispatch(
        "pick",
        {"query": "red", "camera": "front", "pixel_hint": [10, 10]},
    )
    # May fail grasp/reach on mock, but must not be wrist-frame reject.
    assert out.get("reason") != "wrist_pixels_forbidden_for_pick"
