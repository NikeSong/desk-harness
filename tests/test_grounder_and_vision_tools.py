from desk_harness.adapters.embodiment.mock import MockEmbodiment
from desk_harness.perception.grounding.factory import build_grounder
from desk_harness.skills.runtime import SkillRuntime
from desk_harness.tools import TOOL_SCHEMAS


def test_hybrid_grounder_accepts_pixel_hint():
    g = build_grounder({"backend": "hybrid"})
    import numpy as np

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    hits = g.ground(img, "white bowl with lid", camera="front", pixel_hint=[320.0, 240.0])
    assert len(hits) == 1
    assert hits[0].source == "vlm_pixel_hint"
    assert hits[0].query_text == "white bowl with lid"


def test_hybrid_uses_the_given_pixel_without_a_color_catalog():
    g = build_grounder({"backend": "hybrid"})
    import numpy as np

    img = np.zeros((120, 160, 3), dtype=np.uint8)
    img[25:40, 35:50] = (240, 200, 20)
    hits = g.ground(img, "object", camera="front", pixel_hint=[80.0, 80.0])
    assert len(hits) == 1
    assert hits[0].source == "vlm_pixel_hint"
    assert hits[0].pixel_uv == [80.0, 80.0]
    assert g.ground(img, "object", camera="front") == []


def test_locate_tool_schema_has_pixel_hint():
    locate = next(t for t in TOOL_SCHEMAS if t["name"] == "locate")
    assert "pixel_hint" in locate["parameters"]["properties"]
    assert "query" in locate["parameters"]["properties"]


def test_skill_runtime_dispatch_observe():
    skills = SkillRuntime(MockEmbodiment(), measure_backend="hybrid", perception_cfg={"backend": "hybrid"})
    out = skills.observe_desk()
    assert out["ok"] is True
    assert "front" in out["cameras"]
