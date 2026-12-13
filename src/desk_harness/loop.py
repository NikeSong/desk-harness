from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from desk_harness.adapters.embodiment.base import Embodiment
from desk_harness.adapters.model.base import ModelAdapter, ModelMessage
from desk_harness.contracts import assert_no_leak, observation_for_model
from desk_harness.session_log import SessionLog
from desk_harness.skills import SkillRuntime
from desk_harness.tools import ALLOWED_TOOLS, TOOL_SCHEMAS
from desk_harness.verify import episode_success


SYSTEM_PROMPT = """You are a Robot Use Agent for an SO-101 desk arm.
You MUST use the function/tool calling interface on every turn. Never reply with only a text plan.

Rules:
- Never output joint angles.
- Cameras are ground truth for YOU. Tool fields like holding= are only software claims — they can be WRONG.
  Always inspect the attached front/wrist images before the next action.
- Geometry (critical): locate/pick XYZ targets the JAW TIP (TCP), NOT the wrist camera.
  The Seeed wrist camera sits ABOVE and slightly OUTBOARD of the jaws (~8–12 cm).
  Object centered in the WRIST image ≠ grasped — that usually means the LENS is near the object
  while the jaws are still below/behind. Never "servo" the wrist camera onto the object.
  Use FRONT pixel_hint to aim the jaws; use WRIST only to check whether plastic is BETWEEN the two fingers.
- After pick: look at the WRIST image. If the object is still on the table / not in the jaws, pick failed —
  call locate+pick again with a fresh FRONT pixel_hint from what you SEE. Do NOT place.
- Only place when the wrist/front view shows the object actually grasped (in the jaws, not just under the camera).
- Resilience: one failed tool (or one unreachable cube) is NOT the end of a multi-step task.
  Prefer: change pixel_hint / move place_at xy closer to base / shorten push / try another cube /
  call plan(thought=...) to REPLAN remaining steps with safer coordinates.
  Only call done when the instruction is finished, or after many DISTINCT strategies still fail
  (harness may soft-nudge; it will hard-stop only after a large failure budget).
- Reachability: workspace is limited (roughly x≈0.08..0.32, y≈-0.16..0.20). Prefer place_at
  targets near the center of that envelope. If place_at/place/push returns unreachable, KEEP
  holding the object and retry with a closer/safer xy — do NOT give up the whole arrangement.
- If pick cannot reach ONE object: skip it for now, finish other objects, then replan for the
  leftover — do NOT done the whole task because one grasp failed.
- locate/pick/place: query is an open-vocabulary description (e.g. "red cube", "plate").
  Always pass pixel_hint=[u,v] from the FRONT image for grasp XYZ (origin top-left; inside resolution).
  NEVER pass camera='wrist' / raised pixels to pick — that returns wrist_pixels_forbidden_for_pick (not unreachable).
  Wrist images are for confirming the grasp after pick, not for table-plane metrology.
  The hint MUST land on the object's color pixels — not nearby background / other objects.
- After ANY failed tool: you MUST call plan(thought=...) first — write what failed, why, and the next distinct strategy — before retrying locate/pick/place.
- locate success ≠ grasped. You must call pick, then verify on the WRIST image before place.
- If pick returns grasp_failed once: change pixel_hint ONCE — never reuse the same hint/xyz.
- Typical plan: observe_desk → locate → pick → (visually confirm grasp) → place/place_at → …
  → verify_task → done.
- If locate fails: look(), then locate again with a better query or pixel_hint.
- The flat cyan/light-blue dish on the table is the plate (盘子/盒子/盖子). It is NOT the orange cube.
  When the user says 盒子/盖子/淡蓝扁平容器, query="plate" (or 盘子/淡蓝色盒子).
- To PICK UP the plate/box by its edge: pick(query=..., grasp_mode="rim", pixel_hint on the RIM).
  Do NOT grasp the dish center — top-center close only skims the thin rim and fails.
  To PLACE into the plate, place(query="plate") is fine (destination center).
- Free placement / arranging shapes: use place_at with xy_m=[x,y] or anchor_query + offset_xy_m —
  not only place onto another object's center. Invent your own coordinates from the cameras /
  workspace envelope — the harness will not hand you a layout or privileged poses.
- For multi-step designs, call plan(thought=...) with YOUR checklist/coordinates, then execute.
- Layout success is NOT the scene YAML (place_red_in_plate). After arranging, you MUST call
  verify_task. For line / S-like instructions it returns geometric success + metrics/positions.
  If success is false: read the note/metrics, adjust with place_at/push, verify_task again.
  Only call done after verify_task returns success=true. Never done on vibes alone.
- If one cube is unreachable after 1–2 distinct tries: SKIP it, finish with the reachable cubes,
  then verify_task. Do not loop the same pixel_hint / same object.
- Prefer place_at targets in a reachable band (x≈0.14..0.28, |y|≲0.12) with clear spacing
  so the shape is measurable — not a tight clump and not at the workspace rim.
- Short nudges on the table: use push(query=..., delta_xy_m=[dx,dy]); do NOT pick+place for tiny moves.
- Put down a held plate onto the desk: prefer place_at(xy_m near a safe reachable table point);
  gesture open_gripper is a last resort if already above a clear spot.
"""

NAIVE_SYSTEM_PROMPT = """You directly control a 6-DoF SO-101 arm with joint commands (no tools, no IK API).
Each turn you receive the same camera-based object estimates the harness would measure
(front RGB → table-plane xyz in meters). You must map that yourself into joint targets.
Reply with ONE JSON object only, no markdown:
{"action":[shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper]}
Units: degrees. Gripper 0=closed, 70=open. Approximate home: [0,-70,70,60,0,40].
Workspace x roughly 0.08..0.32 m, y roughly -0.16..0.20 m, table z≈0.
"""


@dataclass
class EpisodeResult:
    success: bool
    steps: int
    turns: int
    mode: str
    task: str
    seed: int
    provider: str
    log_path: str
    reason: str | None = None
    agent_believes_success: bool | None = None


def run_episode(
    *,
    embodiment: Embodiment,
    model: ModelAdapter,
    log: SessionLog,
    mode: str,
    task: str,
    seed: int,
    max_steps: int,
    max_agent_turns: int,
    measure_backend: str,
    enable_ik: bool,
    control_hz: int,
    provider_name: str,
    attach_images: bool = True,
    perception_cfg: dict[str, Any] | None = None,
    instruction_override: str | None = None,
    robot_cfg: dict[str, Any] | None = None,
    reset_env: bool = True,
    session_history: list[dict[str, Any]] | None = None,
) -> EpisodeResult:
    used_reset = reset_env
    reopen_error: str | None = None
    instruction = instruction_override or task
    # Emit start ASAP so the console is never "busy with empty log".
    log.emit(
        "episode.start",
        task=task,
        seed=seed,
        mode=mode,
        instruction=instruction,
        reset_env=reset_env,
        phase="opening",
    )
    if reset_env:
        obs = embodiment.reset(seed=seed)
    else:
        # Continue on the same desk layout (console multi-turn session).
        try:
            if hasattr(embodiment, "reopen_episode"):
                obs = embodiment.reopen_episode()
            else:
                obs = embodiment.get_obs() if hasattr(embodiment, "get_obs") else {}
        except Exception as exc:  # noqa: BLE001
            reopen_error = str(exc)
            obs = embodiment.reset(seed=seed)
            used_reset = True
    instruction = instruction_override or (obs or {}).get("instruction") or task
    if instruction_override and hasattr(embodiment, "_instruction"):
        embodiment._instruction = instruction_override
    if reopen_error is not None or used_reset != reset_env:
        log.emit(
            "episode.start",
            task=task,
            seed=seed,
            mode=mode,
            instruction=instruction,
            reset_env=used_reset,
            reopen_error=reopen_error,
            reopen_fallback_reset=bool(reopen_error),
            phase="opened",
        )

    if mode == "naive":
        return _run_naive(
            embodiment=embodiment,
            model=model,
            log=log,
            task=task,
            seed=seed,
            max_steps=max_steps,
            max_agent_turns=max_agent_turns,
            provider_name=provider_name,
            instruction=instruction,
            attach_images=attach_images,
            measure_backend=measure_backend,
        )

    return _run_harness(
        embodiment=embodiment,
        model=model,
        log=log,
        task=task,
        seed=seed,
        max_steps=max_steps,
        max_agent_turns=max_agent_turns,
        measure_backend=measure_backend,
        enable_ik=enable_ik,
        control_hz=control_hz,
        provider_name=provider_name,
        instruction=instruction,
        attach_images=attach_images,
        perception_cfg=perception_cfg,
        robot_cfg=robot_cfg,
        session_history=session_history,
    )


def _failure_gate(
    tool_name: str,
    tool_result: dict[str, Any],
    soft_fail_counts: dict[str, int],
    *,
    soft_limit: int = 6,
    replan_after: int = 1,
    hard_limit: int = 12,
) -> dict[str, Any] | None:
    """
    Soft-first failure policy for multi-step / freeform tasks.

    - Same-pose empty grasp / give_up_grasp → soft (change approach / skip object / replan).
      Never ends the episode on the first blocked approach.
    - Every soft failure insists on plan(thought=...) reflection (replan_after defaults to 1).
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
            "force_plan": True,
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
                "then locate(camera='front', pixel_hint on FRONT) and pick without camera='wrist'."
            ),
            replan_msg=(
                f"Mandatory reflection: {tool_name} used wrist/raised pixels ({reason}). "
                "This is NOT unreachable. Call plan(thought=...) NOW — state: "
                "(1) last error was camera-frame misuse, "
                "(2) next locate+pick uses FRONT only, (3) wrist is confirm-only. Then execute."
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
                "Call locate+pick first (confirm on wrist), then place/place_at. Do not done yet."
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
                "Call plan(thought=...), then look(closer) or a fresh FRONT pixel_hint "
                "slightly toward the base and pick again."
            ),
            replan_msg=(
                f"Mandatory reflection: {tool_name} approach_short. "
                "Call plan(thought=...) — workspace is likely OK; change stance "
                "(look closer / home) and retry pick with a new front hint. Do NOT done."
            ),
        )

    # Same-approach / empty-grasp blocks: anti-loop only — NOT episode kill.
    strategy_reasons = {
        "give_up_grasp",
        "repeated_empty_grasp",
        "grasp_failed_or_unreachable",
        "same_approach_blocked",
        "not_grounded_skip",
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
                "Do NOT call done for the whole task. Change pixel_hint substantially, "
                "skip this object and pick another, or push/place_at leftovers later."
            ),
            replan_msg=(
                f"Replan nudge: repeated grasp trouble ({reason or 'grasp_failed'}). "
                "Call plan(thought=...) — SKIP this cube, finish with reachable ones, then "
                "verify_task. If verify_task already has enough cubes for the shape, stop "
                "retrying the unreachable one. Prefer closer xy (x≈0.18..0.26, |y|≲0.10). "
                "Do NOT done until verify_task success=true."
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
            "Do NOT done the whole task. Try a different object, a fresh pixel_hint, "
            "or look() then locate again."
        ),
        replan_msg=(
            f"Replan nudge: {tool_name} still unreachable. "
            "Call plan(thought=...) — skip this object, arrange the others, then verify_task. "
            "If the layout already matches, done only after verify_task success=true; "
            "otherwise keep adjusting reachable cubes."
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


def _run_harness(
    *,
    embodiment: Embodiment,
    model: ModelAdapter,
    log: SessionLog,
    task: str,
    seed: int,
    max_steps: int,
    max_agent_turns: int,
    measure_backend: str,
    enable_ik: bool,
    control_hz: int,
    provider_name: str,
    instruction: str,
    attach_images: bool,
    perception_cfg: dict[str, Any] | None = None,
    robot_cfg: dict[str, Any] | None = None,
    session_history: list[dict[str, Any]] | None = None,
) -> EpisodeResult:
    skills = SkillRuntime(
        embodiment,
        measure_backend=measure_backend,
        enable_ik=enable_ik,
        control_hz=control_hz,
        task_hint=instruction,
        perception_cfg=perception_cfg,
        robot_cfg=robot_cfg,
    )
    if hasattr(model, "reset_episode"):
        model.reset_episode(instruction)

    fair = measure_backend != "privileged"
    model_vision = bool(getattr(model, "supports_vision", False))
    history_text = _format_session_history(session_history)
    user_parts = []
    if history_text:
        user_parts.append(history_text)
    user_parts.append(
        f"instruction: {instruction}\n"
        "Use tools only. You do not receive simulator ground-truth poses.\n"
        + (
            "Camera frames (front/wrist) are attached — inspect them and guide locate/pick with query and pixel_hint when needed."
            if (attach_images and model_vision)
            else "This provider has no vision; rely on locate() tool measurements (query text only)."
        )
    )
    messages = [
        ModelMessage(role="system", content=SYSTEM_PROMPT),
        ModelMessage(role="user", content="\n\n".join(user_parts)),
    ]
    turns = 0
    sim_steps = 0
    soft_fail_counts: dict[str, int] = {}
    # After any skill failure, next action must be plan(thought=...) before retries.
    must_reflect = False
    last_fail_reason = ""

    while turns < max_agent_turns and sim_steps < max_steps:
        turns += 1
        obs = embodiment.get_obs()
        model_obs = observation_for_model(obs)
        assert_no_leak(model_obs)
        # Vision providers get live cameras; text-only providers do not.
        images = (obs.get("pixels") or {}) if (attach_images and model_vision) else None
        if images and turns == 1:
            # Tell the model exact resolutions so pixel_hint stays in-bounds.
            shapes = []
            for cam, arr in images.items():
                try:
                    shapes.append(f"{cam}={arr.shape[1]}x{arr.shape[0]}")
                except Exception:  # noqa: BLE001
                    pass
            if shapes:
                messages[1] = ModelMessage(
                    role="user",
                    content=str(messages[1].content) + f"\nCamera resolutions: {', '.join(shapes)}. pixel_hint must be inside these bounds.",
                )

        # Attach cameras on a FRESH user turn (not the stale first instruction).
        # Otherwise the model overweight recent tool "holding=" claims and ignores vision.
        request_messages = list(messages)
        if model_vision and attach_images:
            request_messages.append(
                ModelMessage(
                    role="user",
                    content=(
                        f"[live cameras · turn {turns}] FRONT = aim jaws (pixel_hint). "
                        "WRIST = confirm only (camera is ABOVE the jaws — centered under lens ≠ grasped).\n"
                        f"Software holding claim (unreliable): {skills.holding!r}.\n"
                        "Decide the next tool from what you SEE. If not in the jaws, do not place — "
                        "locate/pick with FRONT pixel_hint (never wrist pixels on pick)."
                        + (
                            f"\nMANDATORY: call plan(thought=...) reflecting on last failure "
                            f"({last_fail_reason}) before any other skill."
                            if must_reflect
                            else ""
                        )
                    ),
                )
            )

        log.emit(
            "model.request",
            turn=turns,
            messages=_messages_for_log(request_messages),
            obs=model_obs,
            vision_attached=bool(images),
            cameras=sorted((images or {}).keys()),
        )

        response = model.complete(request_messages, TOOL_SCHEMAS, images=images)
        log.emit(
            "model.response",
            turn=turns,
            text=response.text,
            tool_calls=[{"name": t.name, "arguments": t.arguments} for t in response.tool_calls],
        )

        if not response.tool_calls:
            messages.append(ModelMessage(role="assistant", content=response.text or ""))
            messages.append(ModelMessage(role="user", content="No tool call received. Call a tool (or done)."))
            continue

        messages.append(
            ModelMessage(
                role="assistant",
                content=response.text,
                tool_calls=list(response.tool_calls),
            )
        )

        stop = False
        for call in response.tool_calls:
            if call.name not in ALLOWED_TOOLS:
                log.emit("tool.gated", name=call.name, arguments=call.arguments)
                tool_result = {"ok": False, "gated": True, "reason": "not_allowlisted"}
            elif must_reflect and call.name not in {"plan", "done", "observe_desk", "look"}:
                tool_result = {
                    "ok": False,
                    "reason": "must_reflect_first",
                    "reachable": None,
                    "blocked_tool": call.name,
                    "last_fail_reason": last_fail_reason,
                    "note": (
                        "Harness blocked this call. After a failure you MUST call "
                        "plan(thought=...) first — write what failed, why (camera frame? "
                        "reach? grasp?), and the next distinct strategy — then retry."
                    ),
                }
                log.emit(
                    "tool.result",
                    name=call.name,
                    arguments=call.arguments,
                    result=tool_result,
                )
            else:
                before = _approx_steps(embodiment)
                tool_result = skills.dispatch(call.name, call.arguments or {})
                after = _approx_steps(embodiment)
                sim_steps += max(0, after - before)
                log.emit("tool.result", name=call.name, arguments=call.arguments, result=tool_result)

            assert_no_leak(tool_result if isinstance(tool_result, dict) else {})
            messages.append(
                ModelMessage(
                    role="tool",
                    content=json.dumps(tool_result, ensure_ascii=False, default=str),
                    tool_call_id=call.id,
                    name=call.name,
                )
            )
            force_stop = False
            if isinstance(tool_result, dict) and tool_result.get("ok") is True:
                # Progress resets soft budgets — one success means the episode continues.
                if call.name in {"place_at", "place", "push"}:
                    soft_fail_counts["place_at:unreachable"] = 0
                    soft_fail_counts["place:unreachable"] = 0
                    soft_fail_counts["push:unreachable"] = 0
                    soft_fail_counts["place_at:not_holding"] = 0
                    soft_fail_counts["place:not_holding"] = 0
                    soft_fail_counts["pick:strategy"] = 0
                if call.name in {"pick", "locate"}:
                    soft_fail_counts["pick:unreachable"] = 0
                    soft_fail_counts["locate:unreachable"] = 0
                    soft_fail_counts["pick:strategy"] = 0
                if call.name == "plan":
                    must_reflect = False
                    last_fail_reason = ""
                    # Explicit replan: cool strategy streak so agent can try new coords.
                    soft_fail_counts["pick:strategy"] = max(
                        0, int(soft_fail_counts.get("pick:strategy", 0)) - 2
                    )
                    soft_fail_counts["pick:wrist_pixels"] = 0
            if isinstance(tool_result, dict):
                decision = _failure_gate(call.name, tool_result, soft_fail_counts)
                if decision is not None:
                    if decision.get("force_plan"):
                        must_reflect = True
                        last_fail_reason = str(decision.get("reason") or "")
                    messages.append(
                        ModelMessage(role="user", content=decision["user_message"])
                    )
                    if decision["hard_stop"]:
                        skills.agent_believes_success = False
                        skills.terminated = True
                        force_stop = True
                        must_reflect = False
                        log.emit(
                            "tool.result",
                            name="done",
                            arguments={"reason": decision["reason"]},
                            result={
                                "ok": True,
                                "done": True,
                                "reason": decision["reason"],
                                "success": False,
                                "forced": True,
                                "gate": decision.get("gate"),
                            },
                        )
                    else:
                        log.emit(
                            "harness.retry_nudge",
                            tool=call.name,
                            reason=decision["reason"],
                            soft_count=decision.get("soft_count"),
                            gate=decision.get("gate"),
                            force_plan=bool(decision.get("force_plan")),
                        )
                elif (
                    tool_result.get("ok") is False
                    and call.name not in {"plan", "done", "observe_desk"}
                    and str(tool_result.get("reason") or "") != "must_reflect_first"
                ):
                    # Any other skill failure still forces a written reflection.
                    must_reflect = True
                    last_fail_reason = str(tool_result.get("reason") or "tool_failed")
                    messages.append(
                        ModelMessage(
                            role="user",
                            content=(
                                f"Mandatory reflection: {call.name} failed "
                                f"(reason={last_fail_reason}). Call plan(thought=...) NOW — "
                                "state what went wrong, whether wrist pixels were misused, "
                                "and the next distinct FRONT-based strategy. Do not retry yet."
                            ),
                        )
                    )

            # Never stop on scene YAML GT (place_red_in_plate etc.) — only agent done / truncate.
            if call.name == "done" or skills.terminated or skills.truncated or force_stop:
                stop = True
            elif (not fair) and skills.terminated:
                stop = True

        if stop:
            gt = _ground_truth_success(embodiment, skills)
            ab = skills.agent_believes_success
            # Fair harness: agent verify/done only. Privileged eval may use GT scoreboard.
            reported = bool(ab) if fair else bool(gt)
            log.emit(
                "episode.end",
                success=reported,
                agent_believes_success=ab,
                gt_success=gt,
                steps=sim_steps,
                turns=turns,
                measure_backend=measure_backend,
            )
            return EpisodeResult(
                success=reported,
                steps=sim_steps,
                turns=turns,
                mode="harness",
                task=task,
                seed=seed,
                provider=provider_name,
                log_path=str(log.path),
                reason=None if reported else (skills.last_info or {}).get("failure_reason"),
                agent_believes_success=ab,
            )

    gt = _ground_truth_success(embodiment, skills)
    ab = skills.agent_believes_success
    reported = bool(ab) if fair else bool(gt)
    log.emit(
        "episode.end",
        success=reported,
        agent_believes_success=ab,
        gt_success=gt,
        steps=sim_steps,
        turns=turns,
        reason="budget",
        measure_backend=measure_backend,
    )
    return EpisodeResult(
        success=reported,
        steps=sim_steps,
        turns=turns,
        mode="harness",
        task=task,
        seed=seed,
        provider=provider_name,
        log_path=str(log.path),
        reason="budget" if not reported else None,
        agent_believes_success=ab,
    )


def _run_naive(
    *,
    embodiment: Embodiment,
    model: ModelAdapter,
    log: SessionLog,
    task: str,
    seed: int,
    max_steps: int,
    max_agent_turns: int,
    provider_name: str,
    instruction: str,
    attach_images: bool,
    measure_backend: str,
) -> EpisodeResult:
    """Baseline: same camera observations as harness, but model must invent joint angles.

    Fair contrast = observation parity; differ only in action interface
    (raw joints vs tools/IK skills). Never feed simulator GT object poses.
    """
    if hasattr(model, "reset_episode"):
        model.reset_episode(instruction)

    fair = measure_backend != "privileged"
    turns = 0
    sim_steps = 0
    last_info: dict[str, Any] = {}
    success = False
    home = embodiment.home_action()
    messages: list[ModelMessage] = [ModelMessage(role="system", content=NAIVE_SYSTEM_PROMPT)]

    while turns < max_agent_turns and sim_steps < max_steps:
        turns += 1
        obs = embodiment.get_obs()
        model_obs = observation_for_model(obs)
        assert_no_leak(model_obs)
        scene = _camera_scene_summary(embodiment, instruction, measure_backend=measure_backend)
        assert_no_leak(scene)
        user_content = (
            f"Task: {instruction}\n"
            f"Current joints (deg): {model_obs['agent_pos']}\n"
            f"Camera measurements (same backend as harness locate; NOT simulator GT):\n"
            f"{json.dumps(scene, ensure_ascii=False)}\n"
            "Give the next joint action JSON."
        )
        # Refresh the latest user turn with live measurements (keep short history).
        if len(messages) == 1:
            messages.append(ModelMessage(role="user", content=user_content))
        else:
            messages.append(ModelMessage(role="user", content=user_content))

        images = (obs.get("pixels") or {}) if (attach_images and not fair) else None
        log.emit(
            "model.request",
            turn=turns,
            messages=_messages_for_log(messages),
            obs=model_obs,
            camera_measurements=scene,
        )
        response = model.complete(messages, tools=None, images=images)
        log.emit("model.response", turn=turns, text=response.text)

        action = _parse_naive_action(response.text, home, seed=seed + turns)
        if getattr(model, "name", "") == "rule":
            action = home + np.array(
                [8 * np.sin(turns), -5, 5, 0, 0, -10 if turns % 2 else 10],
                dtype=np.float32,
            )

        chunk = max(1, min(30, max_steps - sim_steps))
        for _ in range(chunk):
            _, _, term, trunc, info = embodiment.step(action.astype(np.float32))
            last_info = info or {}
            sim_steps += 1
            if info.get("is_success"):
                success = True
            if term or trunc or sim_steps >= max_steps:
                break

        messages.append(ModelMessage(role="assistant", content=response.text or str(action.tolist())))
        # Keep context bounded: system + last few exchanges
        if len(messages) > 9:
            messages = [messages[0]] + messages[-8:]
        if success or last_info.get("is_success"):
            break

    if hasattr(embodiment, "ground_truth_success"):
        try:
            success = bool(embodiment.ground_truth_success())
        except Exception:  # noqa: BLE001
            success = episode_success(last_info, success)
    else:
        success = episode_success(last_info, success)
    log.emit("episode.end", success=success, steps=sim_steps, turns=turns, measure_backend=measure_backend)
    return EpisodeResult(
        success=success,
        steps=sim_steps,
        turns=turns,
        mode="naive",
        task=task,
        seed=seed,
        provider=provider_name,
        log_path=str(log.path),
        reason=None if success else "naive_failed",
    )


def _parse_naive_action(text: str | None, home: np.ndarray, *, seed: int) -> np.ndarray:
    if not text:
        rng = np.random.default_rng(seed)
        return home + rng.normal(0, 5, size=6).astype(np.float32)
    try:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            data = json.loads(text[start : end + 1])
            action = np.asarray(data["action"], dtype=np.float32)
            if action.shape == (6,):
                return action
    except Exception:  # noqa: BLE001
        pass
    rng = np.random.default_rng(seed)
    return home + rng.normal(0, 5, size=6).astype(np.float32)


def _messages_for_log(messages: list[ModelMessage]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        item: dict[str, Any] = {"role": m.role, "content": m.content}
        if m.tool_calls:
            item["tool_calls"] = [{"id": t.id, "name": t.name, "arguments": t.arguments} for t in m.tool_calls]
        if m.tool_call_id:
            item["tool_call_id"] = m.tool_call_id
        if m.name:
            item["name"] = m.name
        out.append(item)
    return out


def _approx_steps(embodiment: Embodiment) -> int:
    env = getattr(embodiment, "env", None)
    if env is None:
        return 0
    return int(getattr(env, "step_index", 0) or 0)


def _ground_truth_success(embodiment: Embodiment, skills: SkillRuntime) -> bool:
    """Scoreboard only — never passed into the model prompt/tools in fair mode."""
    if hasattr(embodiment, "ground_truth_success"):
        try:
            return bool(embodiment.ground_truth_success())
        except Exception:  # noqa: BLE001
            pass
    return episode_success(skills.last_info, skills.success)


def _camera_scene_summary(
    embodiment: Embodiment,
    instruction: str,
    *,
    measure_backend: str,
) -> dict[str, Any]:
    """Same perception class as harness locate — camera measure, not body GT."""
    colors = ("red", "blue", "green", "yellow", "orange")
    text = instruction.lower()
    wanted = [c for c in colors if c in text]
    if "plate" in text or "place" in text:
        wanted = list(dict.fromkeys([*wanted, "plate"]))
    if not wanted:
        wanted = ["red", "blue", "plate"]

    if measure_backend == "privileged":
        objects: dict[str, Any] = {}
        for name in wanted:
            try:
                pos = embodiment.body_position(name)
                objects[name] = {
                    "ok": True,
                    "xyz": [float(x) for x in pos],
                    "source": "privileged_ORACLE_CHEAT",
                }
            except Exception as exc:  # noqa: BLE001
                objects[name] = {"ok": False, "reason": str(exc)}
        return {"objects": objects, "note": "privileged debug only"}

    from desk_harness.perception.color_plane import NOMINAL_CUBE_SIZE, locate_in_image

    img = embodiment.camera_image("front")
    if img is None:
        return {"objects": {}, "error": "no_camera"}
    try:
        calib = embodiment.camera_calibration("front")
    except Exception as exc:  # noqa: BLE001
        return {"objects": {}, "error": f"no_calib:{exc}"}

    objects = {}
    for name in wanted:
        z_off = 0.02 if name == "plate" else NOMINAL_CUBE_SIZE / 2
        measured = locate_in_image(
            img,
            name,
            cam_pos=calib["pos"],
            cam_mat=calib["mat"],
            fovy_deg=float(calib["fovy_deg"]),
            z_offset=z_off,
        )
        objects[name] = {
            "ok": measured.get("ok"),
            "xyz": measured.get("xyz"),
            "confidence": measured.get("confidence"),
            "source": measured.get("source", "color_plane"),
            "reason": measured.get("reason"),
        }
    return {
        "camera": "front",
        "objects": objects,
        "note": "estimates from RGB+calib; not simulator ground-truth poses",
    }
