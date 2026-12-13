from desk_harness.adapters.embodiment.mock import MockEmbodiment
from desk_harness.skills import SkillRuntime
from desk_harness.tools import ALLOWED_TOOLS, TOOL_SCHEMAS


def test_unknown_tool_gated():
    skills = SkillRuntime(MockEmbodiment(), measure_backend="privileged")
    out = skills.dispatch("set_joints", {"q": [0, 0, 0, 0, 0, 0]})
    assert out.get("gated") is True
    assert out.get("ok") is False
    assert "unknown_tool" in str(out.get("reason", ""))
    assert "set_joints" not in ALLOWED_TOOLS


def test_place_at_and_push_in_allowlist_and_schema():
    names = {t["name"] for t in TOOL_SCHEMAS}
    assert "place_at" in names
    assert "push" in names
    assert "place_at" in ALLOWED_TOOLS
    assert "push" in ALLOWED_TOOLS

    place_at = next(t for t in TOOL_SCHEMAS if t["name"] == "place_at")
    push = next(t for t in TOOL_SCHEMAS if t["name"] == "push")
    assert {"xy_m", "anchor_query", "offset_xy_m", "z_m"} <= set(
        place_at["parameters"]["properties"]
    )
    assert {"query", "delta_xy_m", "direction_xy"} <= set(push["parameters"]["properties"])
    assert "query" in push["parameters"].get("required", [])


def test_dispatch_known_tools_not_gated_unknown_still_gated():
    """place_at/push are wired; unknown names remain gated even after new tools land."""
    skills = SkillRuntime(MockEmbodiment(), measure_backend="privileged")
    place_out = skills.dispatch("place_at", {"xy_m": [0.2, 0.0]})
    assert place_out.get("gated") is not True
    assert place_out.get("reason") == "not_holding"  # schema path reached

    push_out = skills.dispatch("push", {"query": "red"})
    assert push_out.get("gated") is not True
    assert "bad_tool_args" in str(push_out.get("reason", ""))

    unknown = skills.dispatch("raw_joint_stream", {})
    assert unknown.get("gated") is True
    assert "raw_joint_stream" not in ALLOWED_TOOLS


def test_observe_ok_on_mock():
    skills = SkillRuntime(MockEmbodiment(), measure_backend="privileged")
    out = skills.observe_desk()
    assert out["ok"] is True
    assert "front" in out["cameras"]
