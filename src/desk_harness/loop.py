from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from desk_harness.adapters.embodiment.base import Embodiment
from desk_harness.adapters.model.base import ModelAdapter, ModelMessage
from desk_harness.contracts import assert_no_leak, observation_for_model
from desk_harness.failure_gate import (
    _failure_gate,
    _format_session_history,
    _trim_history,
)
from desk_harness.perception.pixel_space import (
    displayed_size,
    front_only_images,
    map_model_pixels,
    pixels_for_model,
)
from desk_harness.prompts import NAIVE_SYSTEM_PROMPT, SYSTEM_PROMPT
from desk_harness.session_log import SessionLog
from desk_harness.skills import SkillRuntime
from desk_harness.tools import ALLOWED_TOOLS, TOOL_SCHEMAS, batch_execution_mode, load_tool_execution
from desk_harness.verify import episode_success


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
    tools_cfg: dict[str, Any] | None = None,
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
        tools_cfg=tools_cfg,
    )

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
    tools_cfg: dict[str, Any] | None = None,
) -> EpisodeResult:
    tool_execution = tools_cfg or load_tool_execution()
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
            "Only the FRONT image is attached. Describe what you see in a short query; do not click pixels."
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
    last_fail_reason = ""

    while turns < max_agent_turns and sim_steps < max_steps:
        turns += 1
        obs = embodiment.get_obs()
        model_obs = observation_for_model(obs)
        assert_no_leak(model_obs)
        # Vision providers get live cameras; text-only providers do not.
        raw_images = (obs.get("pixels") or {}) if (attach_images and model_vision) else None
        images = front_only_images(raw_images)
        sent_wh: tuple[int, int] | None = None
        native_wh: tuple[int, int] | None = None
        if images and images.get("front") is not None:
            front_arr = images["front"]
            native_h, native_w = int(front_arr.shape[0]), int(front_arr.shape[1])
            max_side = int(getattr(model, "image_max_side", 512) or 512)
            sent_wh = displayed_size(native_w, native_h, max_side)
            native_wh = (native_w, native_h)

        # Attach FRONT only, on a fresh user turn (not the stale first instruction).
        request_messages = list(messages)
        if images is not None and sent_wh is not None:
            sw, sh = sent_wh
            request_messages.append(
                ModelMessage(
                    role="user",
                    content=(
                        f"[live FRONT · turn {turns}] Only the main camera is attached, "
                        f"and the image you see is {sw}x{sh}. "
                        "Describe the object in a short query. If the query could match the wrong object, "
                        "also pass pixel_hint=[u,v] on that object in this image "
                        "(origin top-left, u right, v down).\n"
                        f"Software holding claim (unreliable): {skills.holding!r}.\n"
                        f"Session grasp_offset_xy_m (meters, added to every pick TCP): "
                        f"{[round(float(x), 4) for x in skills._session_grasp_offset_xy]!r}.\n"
                        "Decide the next tool from the FRONT image. YOLO-World finds the box; "
                        "pixel_hint selects which instance when several objects look similar."
                        + (
                            f"\nLast failure reason: {last_fail_reason}. Choose the next distinct action from the FRONT image."
                            if last_fail_reason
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
        # Tool results must stay contiguous after the assistant tool_calls message.
        # A user nudge inserted between them makes the next model request invalid.
        deferred_notes: list[str] = []
        executed, step_delta = _execute_tool_batch(
            calls=list(response.tool_calls),
            skills=skills,
            embodiment=embodiment,
            log=log,
            sent_wh=sent_wh,
            native_wh=native_wh,
            tool_execution=tool_execution,
        )
        sim_steps += step_delta
        for call, tool_args, tool_result in executed:
            assert_no_leak(tool_result if isinstance(tool_result, dict) else {})
            model_result = tool_result
            if (
                isinstance(tool_result, dict)
                and sent_wh is not None
                and native_wh is not None
            ):
                model_result = pixels_for_model(
                    tool_result, native_wh=native_wh, sent_wh=sent_wh
                )
            messages.append(
                ModelMessage(
                    role="tool",
                    content=json.dumps(model_result, ensure_ascii=False, default=str),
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
                    last_fail_reason = ""
                    # Explicit replan: cool strategy streak so agent can try new coords.
                    soft_fail_counts["pick:strategy"] = max(
                        0, int(soft_fail_counts.get("pick:strategy", 0)) - 2
                    )
                    soft_fail_counts["pick:wrist_pixels"] = 0
            if isinstance(tool_result, dict):
                decision = _failure_gate(call.name, tool_result, soft_fail_counts)
                if decision is not None:
                    last_fail_reason = str(decision.get("reason") or last_fail_reason)
                    deferred_notes.append(str(decision["user_message"]))
                    if decision["hard_stop"]:
                        skills.agent_believes_success = False
                        skills.terminated = True
                        force_stop = True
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
                    last_fail_reason = str(tool_result.get("reason") or "tool_failed")
                    deferred_notes.append(
                        f"{call.name} failed (reason={last_fail_reason}). "
                        "Use the FRONT image and this reason to choose the next distinct action. "
                        "Call plan(thought=...) only if the remaining strategy changes."
                    )

            # Scene scorers do not end the episode. Only the agent done() call or truncation does.
            if call.name == "done" or skills.terminated or skills.truncated or force_stop:
                stop = True
            elif (not fair) and skills.terminated:
                stop = True

        for note in deferred_notes:
            messages.append(ModelMessage(role="user", content=note))

        messages = _trim_history(messages)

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
                tool_usage=skills.tool_usage_snapshot(),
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
        tool_usage=skills.tool_usage_snapshot(),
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


def _prepare_tool_args(
    call: Any,
    *,
    sent_wh: tuple[int, int] | None,
    native_wh: tuple[int, int] | None,
) -> dict[str, Any]:
    raw_args = dict(call.arguments or {})
    tool_args = raw_args
    if sent_wh is not None and native_wh is not None and call.name in {
        "locate",
        "pick",
        "place",
        "place_at",
        "push",
        "measure_size",
    }:
        tool_args = map_model_pixels(raw_args, sent_wh=sent_wh, native_wh=native_wh)
        if raw_args.get("pixel_hint") is not None:
            tool_args = {
                **tool_args,
                "pixel_hint_model": list(raw_args["pixel_hint"]),
            }
    return tool_args


def _execute_one_tool(
    call: Any,
    *,
    skills: SkillRuntime,
    embodiment: Embodiment,
    log: SessionLog,
    sent_wh: tuple[int, int] | None,
    native_wh: tuple[int, int] | None,
    emit_log: bool = True,
) -> tuple[Any, dict[str, Any], dict[str, Any], int]:
    blocked_started = time.time()
    if call.name not in ALLOWED_TOOLS:
        if emit_log:
            log.emit("tool.gated", name=call.name, arguments=call.arguments)
        tool_result = {"ok": False, "gated": True, "reason": "not_allowlisted"}
        tool_result["call"] = skills.record_tool_call(
            call.name,
            started_at=blocked_started,
            duration_s=max(0.0, time.time() - blocked_started),
            ok=False,
            reason="not_allowlisted",
            executed=False,
        )
        return call, dict(call.arguments or {}), tool_result, 0
    tool_args = _prepare_tool_args(call, sent_wh=sent_wh, native_wh=native_wh)
    before = _approx_steps(embodiment)
    dispatch_args = {k: v for k, v in tool_args.items() if k != "pixel_hint_model"}
    tool_result = skills.dispatch(call.name, dispatch_args)
    after = _approx_steps(embodiment)
    if emit_log:
        log.emit("tool.result", name=call.name, arguments=tool_args, result=tool_result)
    return call, tool_args, tool_result, max(0, after - before)


def _execute_tool_batch(
    *,
    calls: list[Any],
    skills: SkillRuntime,
    embodiment: Embodiment,
    log: SessionLog,
    sent_wh: tuple[int, int] | None,
    native_wh: tuple[int, int] | None,
    tool_execution: dict[str, Any],
) -> tuple[list[tuple[Any, dict[str, Any], dict[str, Any]]], int]:
    mode = batch_execution_mode([call.name for call in calls], tool_execution)
    log.emit(
        "tool.batch",
        mode=mode,
        names=[call.name for call in calls],
    )
    if mode == "parallel":
        before = _approx_steps(embodiment)
        workers = max(1, len(calls))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    _execute_one_tool,
                    call,
                    skills=skills,
                    embodiment=embodiment,
                    log=log,
                    sent_wh=sent_wh,
                    native_wh=native_wh,
                    emit_log=False,
                )
                for call in calls
            ]
            finished = [future.result() for future in futures]
        # Keep the model-facing order identical to the assistant tool_calls order.
        by_id = {item[0].id: item for item in finished}
        ordered = [by_id[call.id] for call in calls]
        for call, tool_args, tool_result, _steps in ordered:
            if call.name not in ALLOWED_TOOLS:
                log.emit("tool.gated", name=call.name, arguments=call.arguments)
            else:
                log.emit("tool.result", name=call.name, arguments=tool_args, result=tool_result)
        after = _approx_steps(embodiment)
        executed = [(call, args, result) for call, args, result, _steps in ordered]
        return executed, max(0, after - before)

    executed = []
    step_delta = 0
    for call in calls:
        _call, tool_args, tool_result, steps = _execute_one_tool(
            call,
            skills=skills,
            embodiment=embodiment,
            log=log,
            sent_wh=sent_wh,
            native_wh=native_wh,
        )
        executed.append((call, tool_args, tool_result))
        step_delta += steps
    return executed, step_delta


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
    """No object catalog. The model points on the camera image."""
    del embodiment, instruction, measure_backend
    return {
        "objects": {},
        "note": "No automatic object list. Use locate(query=...) so YOLO-World finds the object.",
    }
