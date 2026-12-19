from desk_harness.loop import _failure_gate


def test_place_at_unreachable_is_soft_retry():
    counts: dict[str, int] = {}
    d = _failure_gate(
        "place_at",
        {"ok": False, "reason": "unreachable", "reachable": False},
        counts,
        replan_after=3,  # keep soft (non-replan) gate for this unit test
    )
    assert d is not None
    assert d["hard_stop"] is False
    assert d["gate"] == "place_soft_retry"
    assert "STILL HOLD" in d["user_message"]
    assert counts["place_at:unreachable"] == 1
    assert d.get("force_plan") is False


def test_place_at_unreachable_asks_replan_before_hard():
    counts = {"place_at:unreachable": 2}  # next bump → 3 == replan_after
    d = _failure_gate(
        "place_at",
        {"ok": False, "reason": "unreachable", "reachable": False},
        counts,
        replan_after=3,
        hard_limit=12,
    )
    assert d is not None
    assert d["hard_stop"] is False
    assert d["gate"] == "place_soft_retry_replan"
    assert "plan(" in d["user_message"].lower() or "Replan" in d["user_message"]


def test_first_failure_allows_the_next_action_without_a_forced_plan():
    counts: dict[str, int] = {}
    d = _failure_gate(
        "pick",
        {"ok": False, "reason": "unreachable", "reachable": False},
        counts,
    )
    assert d is not None
    assert d["hard_stop"] is False
    assert d.get("force_plan") is False
    assert not d["gate"].endswith("_replan")
    assert "Do NOT done" in d["user_message"]


def test_wrist_pixels_clear_error_not_unreachable():
    counts: dict[str, int] = {}
    d = _failure_gate(
        "pick",
        {"ok": False, "reason": "wrist_pixels_forbidden_for_pick", "reachable": None},
        counts,
    )
    assert d is not None
    assert d["hard_stop"] is False
    assert d["reason"] == "wrist_pixels_forbidden_for_pick"
    assert "NOT unreachable" in d["user_message"] or "not unreachable" in d["user_message"].lower()
    assert d.get("force_plan") is False


def test_place_at_unreachable_hard_only_after_hard_limit():
    counts = {"place_at:unreachable": 11}
    d = _failure_gate(
        "place_at",
        {"ok": False, "reason": "unreachable", "reachable": False},
        counts,
        hard_limit=12,
    )
    assert d is not None
    assert d["hard_stop"] is True
    assert d["reason"] == "strategy_budget_exhausted"


def test_pick_unreachable_soft_not_immediate_done():
    counts: dict[str, int] = {}
    d = _failure_gate(
        "pick",
        {"ok": False, "reason": "unreachable", "reachable": False},
        counts,
        replan_after=3,
    )
    assert d is not None
    assert d["hard_stop"] is False
    assert "Do NOT done" in d["user_message"]


def test_same_approach_blocked_is_soft_not_hard():
    counts: dict[str, int] = {}
    d = _failure_gate(
        "pick",
        {"ok": False, "reason": "same_approach_blocked"},
        counts,
        replan_after=3,
    )
    assert d is not None
    assert d["hard_stop"] is False
    assert d["gate"] == "grasp_strategy_soft"
    assert "Do NOT" in d["user_message"]


def test_give_up_grasp_is_soft_replan_not_episode_kill():
    counts: dict[str, int] = {}
    d = _failure_gate(
        "pick",
        {"ok": False, "reason": "give_up_grasp", "fail_streak": 2},
        counts,
    )
    assert d is not None
    assert d["hard_stop"] is False
    assert "pick:strategy" in counts

    # After replan_after bumps, insist on plan()
    counts = {"pick:strategy": 2}
    d2 = _failure_gate(
        "pick",
        {"ok": False, "reason": "give_up_grasp"},
        counts,
        replan_after=3,
    )
    assert d2["hard_stop"] is False
    assert d2["gate"] == "grasp_strategy_soft_replan"
    assert "plan" in d2["user_message"].lower()


def test_repeated_empty_grasp_no_longer_immediate_hard():
    counts: dict[str, int] = {}
    d = _failure_gate(
        "pick",
        {"ok": False, "reason": "repeated_empty_grasp"},
        counts,
    )
    assert d is not None
    assert d["hard_stop"] is False
    assert "immediate_hard" not in str(d.get("gate"))


def test_strategy_budget_eventually_hard():
    counts = {"pick:strategy": 11}
    d = _failure_gate(
        "pick",
        {"ok": False, "reason": "give_up_grasp"},
        counts,
        hard_limit=12,
    )
    assert d is not None
    assert d["hard_stop"] is True
    assert d["reason"] == "strategy_budget_exhausted"
