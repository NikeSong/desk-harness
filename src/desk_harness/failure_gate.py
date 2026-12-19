"""Failure nudges and short session history for the agent loop."""

from __future__ import annotations

from typing import Any

from desk_harness.adapters.model.base import ModelMessage


def _failure_gate(
    tool_name: str,
    tool_result: dict[str, Any],
    soft_fail_counts: dict[str, int],
    *,
    soft_limit: int = 6,
    replan_after: int = 2,
    hard_limit: int = 12,
) -> dict[str, Any] | None:
    """
    Soft-first failure policy for multi-step / freeform tasks.

    - Same-pose empty grasp / give_up_grasp → soft (change approach / skip object / replan).
      Never ends the episode on the first blocked approach.
    - Soft failures ask for a different next action. plan(thought=...) is suggested after repeated failures.
    - unreachable place/pick → soft adjust; hard only at hard_limit.
    - Hard stop is a last resort after a large budget of failures with no recovery path left.
    """
    if tool_result.get("ok") is True and not tool_result.get("done"):
        return None
    reason = str(tool_result.get("reason") or "")
    reachable = tool_result.get("reachable")
    soft_limit = max(1, int(soft_limit))
    replan_after = max(1, int(replan_after))
    hard_limit = max(soft_limit, int(hard_limit))

    def _bump(key: str) -> int:
        soft_fail_counts[key] = int(soft_fail_counts.get(key, 0)) + 1
        return soft_fail_counts[key]

    def _soft(
        *,
        key: str,
        gate: str,
        fail_reason: str,
        retry_msg: str,
        replan_msg: str,
    ) -> dict[str, Any]:
        count = _bump(key)
        if count >= hard_limit:
            return {
                "hard_stop": True,
                "reason": "strategy_budget_exhausted",
                "gate": f"{gate}_hard",
                "soft_count": count,
                "force_plan": False,
                "user_message": (
                    f"Harness gate: {count} soft failures without a viable recovery "
                    f"(last reason={fail_reason}). Call done(reason='strategy_budget_exhausted') "
                    "and summarize what remains unfinished. Prefer open_gripper if still holding."
                ),
            }
        want_replan = count >= replan_after
        return {
            "hard_stop": False,
            "reason": fail_reason,
            "gate": f"{gate}_replan" if want_replan else gate,
            "soft_count": count,
            "force_plan": False,
            "user_message": (replan_msg if want_replan else retry_msg)
            + f" (soft {count}/{hard_limit}; hard-stop only at {hard_limit})",
        }

    # Wrong camera frame for grasp — clear error, force reflect, never call it unreachable.
    if reason in {
        "wrist_pixels_forbidden_for_pick",
        "pick_camera_must_be_front",
    }:
        return _soft(
            key=f"{tool_name}:wrist_pixels",
            gate="wrist_pixel_reject",
            fail_reason=reason,
            retry_msg=(
                f"Reflect then fix: {tool_name} rejected wrist/raised pixels ({reason}). "
                "This is NOT unreachable. Call plan(thought=...) explaining the camera-frame mistake, "
                "then locate(camera='front', query=...) and pick without camera='wrist'."
            ),
            replan_msg=(
                f"Mandatory reflection: {tool_name} used wrist/raised pixels ({reason}). "
                "This is NOT unreachable. Call plan(thought=...) NOW — state: "
                "(1) last error was camera-frame misuse, "
                "(2) next locate+pick uses a FRONT query only. Then execute."
            ),
        )

    # place without holding — soft recover, not episode end.
    if reason == "not_holding" and tool_name in {"place", "place_at"}:
        return _soft(
            key=f"{tool_name}:not_holding",
            gate="not_holding_soft",
            fail_reason="not_holding",
            retry_msg=(
                f"Retry nudge: {tool_name} needs a grasped object (not_holding). "
                "Call locate+pick first (confirm on the FRONT image), then place/place_at. Do not done yet."
            ),
            replan_msg=(
                f"Retry nudge: still not_holding on {tool_name}. "
                "Call plan(thought=...) listing remaining objects, then locate+pick a reachable one. "
                "Do NOT done the whole arrangement."
            ),
        )

    # A few cm short of approach — keep retrying with new stance/hint, not "unreachable".
    if reason == "approach_short":
        return _soft(
            key=f"{tool_name}:approach_short",
            gate="approach_short_soft",
            fail_reason="approach_short",
            retry_msg=(
                f"Retry nudge: {tool_name} approach_short (a few cm). NOT unreachable. "
                "Call plan(thought=...), then look(closer) or refine the query and pick again."
            ),
            replan_msg=(
                f"Mandatory reflection: {tool_name} approach_short. "
                "Call plan(thought=...) — workspace is likely OK; change stance "
                "(look closer / home) and retry pick. Do NOT done."
            ),
        )

    # Wrong UV scale (e.g. 780 on a 640-wide frame) — not "object missing".
    if reason == "pixel_hint_out_of_bounds":
        wh = tool_result.get("image_wh") or [640, 360]
        return _soft(
            key=f"{tool_name}:pixel_oob",
            gate="pixel_hint_oob_soft",
            fail_reason="pixel_hint_out_of_bounds",
            retry_msg=(
                f"Retry nudge: pixel_hint outside camera frame ({wh[0]}x{wh[1]}). "
                f"Re-read the attached image and pass u∈[0,{int(wh[0]) - 1}], "
                f"v∈[0,{int(wh[1]) - 1}]."
            ),
            replan_msg=(
                f"Mandatory reflection: pixel_hint_out_of_bounds on {wh[0]}x{wh[1]}. "
                "Call plan(thought=...) naming an in-bounds [u,v] on the object, "
                "then locate again. Do NOT reuse 700+/800+ u on a 640-wide image."
            ),
        )

    # Same-approach / empty-grasp blocks: anti-loop only — NOT episode kill.
    strategy_reasons = {
        "give_up_grasp",
        "repeated_empty_grasp",
        "grasp_failed_or_unreachable",
        "same_approach_blocked",
        "not_grounded_skip",
        "grasp_empty",
    }
    if reason in strategy_reasons or (
        reason == "grasp_failed" and int(tool_result.get("fail_streak") or 0) >= 2
    ):
        return _soft(
            key="pick:strategy",
            gate="grasp_strategy_soft",
            fail_reason=reason or "grasp_failed",
            retry_msg=(
                f"Retry nudge: grasp approach blocked ({reason or 'grasp_failed'}). "
                "Do NOT call done for the whole task. Refine the query, "
                "skip this object and pick another, or push/place_at leftovers later."
            ),
            replan_msg=(
                f"Replan nudge: repeated grasp trouble ({reason or 'grasp_failed'}). "
                "Call plan(thought=...) — refine the query or skip this object and continue "
                "the rest of the instruction. Do NOT done the whole task after one miss."
            ),
        )

    is_unreach = reason in {
        "unreachable",
        "unreachable_or_limit",
    } or (
        reachable is False
        and reason
        in {
            "",
            "unreachable",
            "unreachable_or_limit",
            "place_at_failed:unreachable",
            "grasp_failed",
        }
    )

    if not is_unreach and not (
        tool_name in {"place_at", "place", "push", "pick", "locate"} and reachable is False
    ):
        return None

    if tool_name in {"place_at", "place", "push"}:
        return _soft(
            key=f"{tool_name}:unreachable",
            gate="place_soft_retry",
            fail_reason=reason or "unreachable",
            retry_msg=(
                f"Retry nudge: {tool_name} target out of reach. "
                "You likely STILL HOLD the object — do NOT call done. "
                "Retry place_at with xy closer to workspace center "
                "(prefer x≈0.18..0.26, |y|≲0.10), or shorten push delta."
            ),
            replan_msg=(
                f"Replan nudge: {tool_name} still unreachable. KEEP holding. "
                "Call plan(thought=...) with safer drop points, then place_at again. "
                "After a successful place, continue the rest of the instruction."
            ),
        )

    # pick / locate unreachable — skip object / replan, don't abort multi-object plans.
    return _soft(
        key=f"{tool_name}:unreachable",
        gate="pick_soft_retry",
        fail_reason=reason or "unreachable",
        retry_msg=(
            f"Retry nudge: this object/approach looks out of reach. "
            "Do NOT done the whole task. Try a different object, refine the query, "
            "or look() then locate again."
        ),
        replan_msg=(
            f"Replan nudge: {tool_name} still unreachable. "
            "Call plan(thought=...) — skip this object or change the approach, then continue. "
            "Do NOT done the whole instruction after one miss."
        ),
    )


def _format_session_history(
    history: list[dict[str, Any]] | None,
    *,
    max_turns: int = 8,
    instr_max: int = 120,
) -> str:
    if not history:
        return ""
    lines = ["Prior session turns (same desk, do not re-do finished work blindly):"]
    for i, turn in enumerate(list(history)[-max_turns:], 1):
        instr = str(turn.get("instruction") or "").replace("\n", " ").strip()
        if len(instr) > instr_max:
            instr = instr[: instr_max - 1] + "…"
        success = turn.get("success")
        reason = turn.get("reason") or turn.get("error") or ""
        reason_s = str(reason).replace("\n", " ").strip()
        if len(reason_s) > 80:
            reason_s = reason_s[:79] + "…"
        lines.append(f"- turn{i}: 「{instr}」 → success={success} reason={reason_s}")
    return "\n".join(lines)


def _trim_history(messages: list[ModelMessage], *, keep_tail: int = 40) -> list[ModelMessage]:
    """Keep the instruction and the latest tool turns so later requests stay small."""
    if len(messages) <= keep_tail + 2:
        return messages
    head = messages[:2]
    start = len(messages) - keep_tail
    # A tail must not begin inside a tool-result group, or after the assistant
    # that issued those calls. Walk back to that assistant.
    while start > 2 and messages[start].role != "assistant":
        start -= 1
    return head + messages[start:]
