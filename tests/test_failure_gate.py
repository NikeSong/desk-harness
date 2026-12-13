from desk_harness.loop import _failure_gate


def test_place_at_unreachable_is_soft_retry():
    counts: dict[str, int] = {}
    d = _failure_gate(
        "place_at",
        {"ok": False, "reason": "unreachable", "reachable": False},
        counts,
    )
    assert d is not None
    assert d["hard_stop"] is False
    assert d["gate"] == "place_soft_retry"
    assert "STILL HOLD" in d["user_message"]
    assert counts["place_at:unreachable"] == 1


def test_place_at_unreachable_hard_after_soft_limit():
    counts = {"place_at:unreachable": 3}
    d = _failure_gate(
        "place_at",
        {"ok": False, "reason": "unreachable", "reachable": False},
        counts,
        soft_limit=4,
    )
    assert d is not None
    assert d["hard_stop"] is True
    assert d["reason"] == "unreachable_after_retries"


def test_pick_unreachable_soft_not_immediate_done():
    counts: dict[str, int] = {}
    d = _failure_gate(
        "pick",
        {"ok": False, "reason": "unreachable", "reachable": False},
        counts,
    )
    assert d is not None
    assert d["hard_stop"] is False
    assert "Do NOT done" in d["user_message"]


def test_repeated_empty_grasp_still_hard():
    counts: dict[str, int] = {}
    d = _failure_gate(
        "pick",
        {"ok": False, "reason": "repeated_empty_grasp"},
        counts,
    )
    assert d is not None
    assert d["hard_stop"] is True
    assert d["gate"] == "immediate_hard"
