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


def test_hybrid_rejects_color_mismatched_hint_for_hsv_snap():
    """Bad VLM hint off yellow must not be used as grasp UV — snap/fallback to HSV."""
    g = build_grounder({"backend": "hybrid"})
    import numpy as np

    img = np.zeros((120, 160, 3), dtype=np.uint8)
    # Paint a yellow blob at (40, 30); leave hint on empty black (80, 80).
    img[25:40, 35:50] = (20, 200, 240)  # approx yellow in BGR? color_plane uses HSV from RGB
    # Use RGB yellow
    img[25:40, 35:50] = (240, 200, 20)
    hits = g.ground(img, "yellow cube", camera="front", pixel_hint=[80.0, 80.0])
    assert hits, "expected HSV fallback/snap"
    assert hits[0].source in {"vlm_hint_snapped_to_hsv", "hsv_after_bad_vlm_hint", "legacy_hsv_from_query_text"}
    assert hits[0].source != "vlm_pixel_hint_color_mismatch"
    u, v = hits[0].pixel_uv
    assert 30 <= u <= 55 and 20 <= v <= 45


def test_locate_tool_schema_has_pixel_hint():
    locate = next(t for t in TOOL_SCHEMAS if t["name"] == "locate")
    assert "pixel_hint" in locate["parameters"]["properties"]
    assert "query" in locate["parameters"]["properties"]


def test_skill_runtime_dispatch_observe():
    skills = SkillRuntime(MockEmbodiment(), measure_backend="hybrid", perception_cfg={"backend": "hybrid"})
    out = skills.observe_desk()
    assert out["ok"] is True
    assert "front" in out["cameras"]
