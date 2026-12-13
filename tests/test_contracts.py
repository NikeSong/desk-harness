from desk_harness.contracts import assert_no_leak, observation_for_model


def test_observation_strips_cheat_signals():
    raw = {
        "agent_pos": [0, -90, 90, 90, 0, 40],
        "pixels": {"front": object(), "wrist": object()},
        "instruction": "pick red",
        "reward": 1.0,
        "object_poses": {"red": [0, 0, 0]},
        "is_success": True,
    }
    obs = observation_for_model(raw)
    assert "reward" not in obs
    assert "object_poses" not in obs
    assert obs["cameras"] == ["front", "wrist"]
    assert_no_leak(obs)


def test_assert_no_leak_raises():
    try:
        assert_no_leak({"reward": 1})
        assert False, "expected AssertionError"
    except AssertionError:
        pass
