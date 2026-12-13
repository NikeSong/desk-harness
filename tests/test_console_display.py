from desk_harness.console.display import to_display_event


def test_filters_model_request():
    assert to_display_event({"ts": 1, "kind": "model.request", "turn": 1}) is None


def test_assistant_and_tool():
    a = to_display_event(
        {
            "ts": 1,
            "kind": "model.response",
            "turn": 2,
            "text": "locate first",
            "tool_calls": [{"name": "locate", "arguments": {"query": "red cube"}}],
        }
    )
    assert a is not None
    assert a["type"] == "assistant"
    assert a["tool_calls"][0]["name"] == "locate"

    t = to_display_event(
        {
            "ts": 2,
            "kind": "tool.result",
            "name": "locate",
            "arguments": {"query": "red cube"},
            "result": {"ok": True, "xyz_base": [0.1, 0.2, 0.01], "noise": {"x": 1}},
        }
    )
    assert t is not None
    assert t["type"] == "tool_result"
    assert t["ok"] is True
    assert "xyz_base" in t["result"]
    assert "noise" not in t["result"]


def test_episode_end():
    e = to_display_event(
        {"ts": 3, "kind": "episode.end", "success": True, "steps": 10, "turns": 3}
    )
    assert e is not None
    assert e["type"] == "run_end"
    assert e["success"] is True


def test_push_and_place_at_result_keys_kept():
    push = to_display_event(
        {
            "ts": 4,
            "kind": "tool.result",
            "name": "push",
            "arguments": {"query": "red", "delta_xy_m": [0.03, 0.0]},
            "result": {
                "ok": True,
                "from_xyz": [0.2, 0.0, 0.01],
                "to_xyz": [0.23, 0.0, 0.01],
                "delta_applied": [0.03, 0.0],
                "noise": True,
            },
        }
    )
    assert push is not None
    assert "from_xyz" in push["result"]
    assert "delta_applied" in push["result"]
    assert "noise" not in push["result"]

    place_at = to_display_event(
        {
            "ts": 5,
            "kind": "tool.result",
            "name": "place_at",
            "arguments": {"xy_m": [0.2, 0.05]},
            "result": {
                "ok": True,
                "placed": "red",
                "xyz": [0.2, 0.05, 0.03],
                "anchor_xyz": [0.18, 0.0, 0.02],
                "internal": {"x": 1},
            },
        }
    )
    assert place_at is not None
    assert place_at["result"]["placed"] == "red"
    assert "anchor_xyz" in place_at["result"]
    assert "internal" not in place_at["result"]
