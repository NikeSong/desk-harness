import numpy as np

from desk_harness.adapters.embodiment.mock import MockEmbodiment
from desk_harness.perception.grounding.factory import build_grounder
from desk_harness.skills.runtime import SkillRuntime
from desk_harness.tools import TOOL_SCHEMAS


class _FakeDetector:
    def detect(self, image, prompts):
        del image
        return {
            "ok": True,
            "model": "v2-s",
            "image_wh": [64, 64],
            "detections": [
                {
                    "class_name": prompts[0],
                    "confidence": 0.91,
                    "center_uv": [32.0, 32.0],
                    "box_xywh": [20.0, 22.0, 24.0, 20.0],
                }
            ],
        }


def test_hybrid_grounder_accepts_pixel_hint():
    g = build_grounder({"backend": "hybrid"})
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    hits = g.ground(img, "white bowl with lid", camera="front", pixel_hint=[320.0, 240.0])
    assert len(hits) == 1
    assert hits[0].source == "vlm_pixel_hint"
    assert hits[0].query_text == "white bowl with lid"


def test_default_grounder_is_yolo_world_and_ignores_model_pixels():
    g = build_grounder({"backend": "yolo_world", "detector": _FakeDetector(), "min_confidence": 0.05})
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    hits = g.ground(img, "white bowl with lid", camera="front", pixel_hint=[1.0, 1.0])
    assert len(hits) == 1
    assert hits[0].source == "yolo_world"
    assert hits[0].pixel_uv == [32.0, 32.0]
    assert hits[0].box_xywh == [20.0, 22.0, 24.0, 20.0]


def test_locate_tool_schema_has_query_not_pixel_hint():
    locate = next(t for t in TOOL_SCHEMAS if t["name"] == "locate")
    assert "query" in locate["parameters"]["properties"]
    assert "pixel_hint" not in locate["parameters"]["properties"]
    assert "box_hint_xywh" not in locate["parameters"]["properties"]
    names = {t["name"] for t in TOOL_SCHEMAS}
    assert "measure_size" in names


def test_skill_runtime_dispatch_observe():
    skills = SkillRuntime(MockEmbodiment(), measure_backend="yolo_world", perception_cfg={"backend": "yolo_world"})
    out = skills.observe_desk()
    assert out["ok"] is True
    assert "front" in out["cameras"]
