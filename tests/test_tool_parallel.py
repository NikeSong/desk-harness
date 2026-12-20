import json
import time
from pathlib import Path

import numpy as np

from desk_harness.adapters.embodiment.mock import MockEmbodiment
from desk_harness.adapters.model.base import ModelAdapter, ModelMessage, ModelResponse, ToolCall
from desk_harness.loop import run_episode
from desk_harness.session_log import SessionLog
from desk_harness.tools import ALLOWED_TOOLS, batch_execution_mode, load_tool_execution


class _SlowDetector:
    def __init__(self, delay_s: float = 0.15):
        self.delay_s = delay_s
        self.active = 0
        self.max_active = 0
        self.calls = 0

    def detect(self, image, prompts):
        self.calls += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        time.sleep(self.delay_s)
        self.active -= 1
        h, w = int(image.shape[0]), int(image.shape[1])
        query = str((prompts or ["object"])[0])
        return {
            "ok": True,
            "image_wh": [w, h],
            "detections": [
                {
                    "class_name": query,
                    "confidence": 0.9,
                    "center_uv": [w / 2, h / 2],
                    "box_xywh": [w / 2 - 6, h / 2 - 4, 12, 8],
                }
            ],
        }


class _ScriptedModel(ModelAdapter):
    name = "scripted"
    supports_vision = False
    supports_tools = True

    def __init__(self, turns: list[list[ToolCall]]):
        self.turns = list(turns)

    def complete(
        self,
        messages: list[ModelMessage],
        tools: list[dict] | None = None,
        *,
        images: dict | None = None,
    ) -> ModelResponse:
        del messages, tools, images
        calls = self.turns.pop(0) if self.turns else [
            ToolCall(id="done", name="done", arguments={"reason": "finished"})
        ]
        return ModelResponse(text="", tool_calls=calls)


def test_every_tool_declares_serial_and_parallel():
    execution = load_tool_execution()
    assert set(execution) >= ALLOWED_TOOLS
    for name in ALLOWED_TOOLS:
        flags = execution[name]
        assert flags["serial"] is True
        assert isinstance(flags["parallel"], bool)
    for name in ("locate", "measure_size", "observe_desk", "verify_task"):
        assert execution[name]["parallel"] is True
    for name in ("pick", "place", "place_at", "push", "look", "gesture", "done", "plan", "set_grasp_offset"):
        assert execution[name]["parallel"] is False


def test_batch_mode_requires_every_call_to_allow_parallel():
    execution = load_tool_execution()
    assert batch_execution_mode(["locate", "locate", "measure_size"], execution) == "parallel"
    assert batch_execution_mode(["locate", "pick"], execution) == "serial"
    assert batch_execution_mode(["locate"], execution) == "serial"
    assert batch_execution_mode(["locate", "not_a_tool"], execution) == "serial"


def test_parallel_locates_overlap_and_keep_call_order(tmp_path: Path):
    detector = _SlowDetector(delay_s=0.2)
    log = SessionLog(tmp_path / "parallel.jsonl")
    model = _ScriptedModel(
        [
            [
                ToolCall(id="a", name="locate", arguments={"query": "left object"}),
                ToolCall(id="b", name="locate", arguments={"query": "right object"}),
            ],
            [ToolCall(id="done", name="done", arguments={"reason": "looked"})],
        ]
    )
    t0 = time.perf_counter()
    run_episode(
        embodiment=MockEmbodiment(),
        model=model,
        log=log,
        mode="harness",
        task="mock",
        seed=0,
        max_steps=20,
        max_agent_turns=4,
        measure_backend="yolo_world",
        enable_ik=True,
        control_hz=30,
        provider_name="scripted",
        attach_images=False,
        perception_cfg={
            "backend": "yolo_world",
            "detector": detector,
            "min_confidence": 0.05,
        },
        instruction_override="Locate the objects.",
    )
    elapsed = time.perf_counter() - t0
    log.close()
    events = [json.loads(line) for line in (tmp_path / "parallel.jsonl").read_text().splitlines() if line.strip()]
    batches = [event for event in events if event["kind"] == "tool.batch"]
    assert batches[0]["mode"] == "parallel"
    results = [event for event in events if event["kind"] == "tool.result" and event["name"] == "locate"]
    assert [event["arguments"]["query"] for event in results] == ["left object", "right object"]
    # One locate already overlaps front and wrist. Two parallel locates reach four.
    assert detector.max_active >= 4
    assert elapsed < 0.7


def test_mixed_batch_with_pick_stays_serial(tmp_path: Path):
    detector = _SlowDetector(delay_s=0.12)
    log = SessionLog(tmp_path / "serial.jsonl")
    model = _ScriptedModel(
        [
            [
                ToolCall(id="a", name="locate", arguments={"query": "left object"}),
                ToolCall(id="b", name="pick", arguments={"query": "left object"}),
            ],
            [ToolCall(id="done", name="done", arguments={"reason": "stopped"})],
        ]
    )
    run_episode(
        embodiment=MockEmbodiment(),
        model=model,
        log=log,
        mode="harness",
        task="mock",
        seed=0,
        max_steps=40,
        max_agent_turns=4,
        measure_backend="yolo_world",
        enable_ik=True,
        control_hz=30,
        provider_name="scripted",
        attach_images=False,
        perception_cfg={
            "backend": "yolo_world",
            "detector": detector,
            "min_confidence": 0.05,
        },
        instruction_override="Pick the object.",
    )
    log.close()
    events = [json.loads(line) for line in (tmp_path / "serial.jsonl").read_text().splitlines() if line.strip()]
    batches = [event for event in events if event["kind"] == "tool.batch"]
    assert batches[0]["mode"] == "serial"
    names = [event["name"] for event in events if event["kind"] == "tool.result"]
    assert names[:2] == ["locate", "pick"]
    locate = next(event for event in events if event["kind"] == "tool.result" and event["name"] == "locate")
    pick = next(event for event in events if event["kind"] == "tool.result" and event["name"] == "pick")
    locate_end = float(locate["result"]["call"]["ended_at"])
    pick_start = float(pick["result"]["call"]["started_at"])
    assert pick_start >= locate_end - 1e-3


def test_client_allows_overlapping_detector_requests():
    import httpx

    from desk_harness.perception.detect import YoloWorldClient

    active = {"n": 0, "max": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        active["n"] += 1
        active["max"] = max(active["max"], active["n"])
        time.sleep(0.08)
        active["n"] -= 1
        return httpx.Response(
            200,
            json={
                "predictions": [
                    {
                        "x": 8.0,
                        "y": 8.0,
                        "width": 4.0,
                        "height": 4.0,
                        "confidence": 0.9,
                        "class_name": "cup",
                    }
                ]
            },
        )

    client = YoloWorldClient(
        {
            "api_key": "test-key",
            "transport": httpx.MockTransport(handler),
            "max_concurrency": 4,
        }
    )
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(client.detect, image, ["cup"]) for _ in range(2)]
        outs = [future.result() for future in futures]
    assert all(item["ok"] for item in outs)
    assert active["max"] >= 2
