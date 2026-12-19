import time

import numpy as np

from desk_harness.adapters.embodiment.mock import MockEmbodiment
from desk_harness.adapters.model.base import ModelMessage
from desk_harness.loop import _trim_history
from desk_harness.perception.track import LiveBoxTrack, follow_box
from desk_harness.skills.runtime import SkillRuntime


class _SlowPairDetector:
    def __init__(self):
        self.active = 0
        self.max_active = 0

    def detect(self, image, prompts):
        del prompts
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        time.sleep(0.05)
        self.active -= 1
        h, w = int(image.shape[0]), int(image.shape[1])
        return {
            "ok": True,
            "image_wh": [w, h],
            "detections": [
                {
                    "class_name": "cup",
                    "confidence": 0.9,
                    "center_uv": [w / 2, h / 2],
                    "box_xywh": [w / 2 - 6, h / 2 - 4, 12, 8],
                }
            ],
        }


def test_follow_box_tracks_a_shifted_patch():
    prev = np.zeros((48, 48, 3), dtype=np.uint8)
    prev[16:28, 14:26] = np.arange(12 * 12 * 3, dtype=np.uint8).reshape(12, 12, 3)
    cur = np.zeros((48, 48, 3), dtype=np.uint8)
    cur[18:30, 20:32] = prev[16:28, 14:26]
    moved = follow_box(prev, cur, [14, 16, 12, 12], search_px=10)
    assert moved is not None
    assert abs(moved[0] - 20) <= 2
    assert abs(moved[1] - 18) <= 2


def test_locate_detects_front_and_wrist_together():
    detector = _SlowPairDetector()
    skills = SkillRuntime(
        MockEmbodiment(),
        measure_backend="yolo_world",
        perception_cfg={"backend": "yolo_world", "detector": detector, "min_confidence": 0.05},
    )
    located = skills.locate("cup")
    assert located["ok"] is True
    assert detector.max_active >= 2


def test_live_track_reanchors_from_detector():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[10:18, 10:18] = 180

    class _Det:
        def detect(self, frame, prompts):
            del frame, prompts
            return {
                "ok": True,
                "detections": [
                    {
                        "center_uv": [20.0, 20.0],
                        "box_xywh": [16.0, 16.0, 8.0, 8.0],
                        "confidence": 0.8,
                    }
                ],
            }

    track = LiveBoxTrack(
        _Det(),
        "cup",
        box_xywh=[10, 10, 8, 8],
        center_uv=[14, 14],
        image=image,
        detect_every_s=0.0,
    )
    track.observe(image)
    time.sleep(0.05)
    snap = track.observe(image)
    track.close()
    assert snap["ok"] is True
    assert snap["source"] == "detect"
    assert snap["center_uv"] == [20.0, 20.0]


def test_live_track_ignores_a_detection_on_another_instance():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[10:18, 10:18] = 180

    class _Det:
        def detect(self, frame, prompts):
            del frame, prompts
            return {
                "ok": True,
                "detections": [
                    {
                        "center_uv": [52.0, 52.0],
                        "box_xywh": [48.0, 48.0, 8.0, 8.0],
                        "confidence": 0.95,
                    },
                    {
                        "center_uv": [15.0, 15.0],
                        "box_xywh": [11.0, 11.0, 8.0, 8.0],
                        "confidence": 0.4,
                    },
                ],
            }

    track = LiveBoxTrack(
        _Det(),
        "cup",
        box_xywh=[10, 10, 8, 8],
        center_uv=[14, 14],
        image=image,
        detect_every_s=0.0,
    )
    track.observe(image)
    time.sleep(0.05)
    snap = track.observe(image)
    track.close()
    assert snap["ok"] is True
    assert snap["source"] == "detect"
    assert snap["center_uv"] == [15.0, 15.0]


def test_trim_history_keeps_tool_pairs():
    messages = [ModelMessage(role="system", content="s"), ModelMessage(role="user", content="go")]
    for i in range(12):
        messages.append(ModelMessage(role="assistant", content="", tool_calls=[]))
        messages.append(ModelMessage(role="tool", content=str(i), tool_call_id=str(i)))
    trimmed = _trim_history(messages, keep_tail=6)
    assert trimmed[0].role == "system"
    assert trimmed[1].role == "user"
    assert trimmed[2].role != "tool"
    assert len(trimmed) < len(messages)


def test_trim_history_keeps_parallel_tool_results_with_their_call():
    messages = [
        ModelMessage(role="system", content="s"),
        ModelMessage(role="user", content="go"),
    ]
    for i in range(8):
        messages.append(ModelMessage(role="assistant", content=f"old {i}"))
        messages.append(ModelMessage(role="user", content=f"note {i}"))
    messages.append(
        ModelMessage(
            role="assistant",
            content="",
            tool_calls=[],
        )
    )
    messages.append(ModelMessage(role="tool", content="a", tool_call_id="a", name="locate"))
    messages.append(ModelMessage(role="tool", content="b", tool_call_id="b", name="locate"))
    messages.append(ModelMessage(role="user", content="locate failed"))
    trimmed = _trim_history(messages, keep_tail=3)
    roles = [m.role for m in trimmed]
    assert roles[:2] == ["system", "user"]
    assert "tool" not in roles[:3]
    first_tool = roles.index("tool")
    assert roles[first_tool - 1] == "assistant"
    assert roles[first_tool : first_tool + 2] == ["tool", "tool"]
