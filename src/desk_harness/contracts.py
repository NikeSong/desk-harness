from __future__ import annotations

from typing import Any

# Signals that must never reach the planning model (R²SI-style observation contract).
_FORBIDDEN_MODEL_KEYS = {
    "reward",
    "score",
    "object_poses",
    "gt_poses",
    "depth",
    "step_limit",
    "remaining_steps",
    "is_success",
    "failure_reason",
    "sampled",
}


def observation_for_model(raw: dict[str, Any]) -> dict[str, Any]:
    """Whitelist observation fields visible to the LLM."""
    pixels = raw.get("pixels") or {}
    agent = raw.get("agent_pos")
    if agent is None:
        agent_pos: list[float] = []
    else:
        agent_pos = [float(x) for x in list(agent)]
    return {
        "agent_pos": agent_pos,
        "cameras": sorted(pixels.keys()),
        "instruction": raw.get("instruction"),
        # Images stay out-of-band; loop attaches them explicitly.
    }


def assert_no_leak(payload: dict[str, Any]) -> None:
    leaked = _FORBIDDEN_MODEL_KEYS & set(payload)
    if leaked:
        raise AssertionError(f"Forbidden keys leaked into model context: {sorted(leaked)}")
