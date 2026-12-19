import httpx
import numpy as np

from desk_harness.adapters.embodiment.mock import MockEmbodiment
from desk_harness.capabilities.extent import pixels_from_box
from desk_harness.perception.detect import YoloWorldClient, prediction_to_detection
from desk_harness.skills.runtime import SkillRuntime


class _FakeDetector:
    def __init__(self, detections):
        self.detections = detections
        self.calls = 0

    def detect(self, image, prompts):
        self.calls += 1
        h, w = int(image.shape[0]), int(image.shape[1])
        return {
            "ok": True,
            "model": "v2-s",
            "image_wh": [w, h],
            "prompts": list(prompts),
            "detections": list(self.detections),
        }


def test_prediction_center_box_converts_to_xywh():
    det = prediction_to_detection(
        {"x": 40.0, "y": 30.0, "width": 10.0, "height": 8.0, "confidence": 0.7, "class_name": "cup"}
    )
    assert det is not None
    assert det["center_uv"] == [40.0, 30.0]
    assert det["box_xywh"] == [35.0, 26.0, 10.0, 8.0]


def test_client_posts_query_and_reads_predictions():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        body = request.read()
        seen["body"] = body
        return httpx.Response(
            200,
            json={
                "predictions": [
                    {
                        "x": 16.0,
                        "y": 18.0,
                        "width": 8.0,
                        "height": 6.0,
                        "confidence": 0.8,
                        "class_name": "black watch",
                    }
                ]
            },
        )

    client = YoloWorldClient(
        {
            "api_key": "test-key",
            "api_url": "https://serverless.roboflow.com",
            "transport": httpx.MockTransport(handler),
        }
    )
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    out = client.detect(img, ["black watch"])
    assert out["ok"] is True
    assert seen["url"].endswith("/yolo_world/infer")
    assert seen["auth"] == "Bearer test-key"
    assert b"black watch" in seen["body"]
    assert out["detections"][0]["center_uv"] == [16.0, 18.0]


def test_missing_api_key_is_explicit():
    client = YoloWorldClient({"api_key": ""})
    out = client.detect(np.zeros((8, 8, 3), dtype=np.uint8), ["cup"])
    assert out["ok"] is False
    assert out["reason"] == "roboflow_api_key_missing"


def test_locate_and_size_close_the_loop_from_detection():
    detector = _FakeDetector(
        [
            {
                "class_name": "cup",
                "confidence": 0.88,
                "center_uv": [32.0, 32.0],
                "box_xywh": [20.0, 24.0, 24.0, 16.0],
            }
        ]
    )
    skills = SkillRuntime(
        MockEmbodiment(),
        measure_backend="yolo_world",
        perception_cfg={"backend": "yolo_world", "detector": detector, "min_confidence": 0.05},
    )
    located = skills.locate("cup", pixel_hint=[32.0, 32.0])
    assert located["ok"] is True
    assert located["source"].endswith("yolo_world")
    assert located["center_uv"] == [32.0, 32.0]
    assert located["box_xywh"] == [20.0, 24.0, 24.0, 16.0]
    assert located["size"]["height_known"] is False
    assert located["size"]["length_m"] > 0
    sized = skills.measure_size("cup")
    assert sized["ok"] is True
    assert sized["height_known"] is False
    assert sized["center_uv"] == [32.0, 32.0]
    assert detector.calls >= 2
    pointed = skills.locate("cup", pixel_hint=[4.0, 58.0])
    assert pointed["ok"] is True
    assert pointed["source"].endswith("pixel_hint")
    assert pointed["center_uv"] == [4.0, 58.0]


def test_box_border_samples_include_corners():
    pts = pixels_from_box([10.0, 20.0, 8.0, 6.0], samples_per_edge=1)
    assert [10.0, 20.0] in pts
    assert [18.0, 26.0] in pts
