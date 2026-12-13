"""把 SessionLog 原始事件压成展示端卡片（只留业务关键信息）。"""

from __future__ import annotations

from typing import Any


def to_display_event(raw: dict[str, Any]) -> dict[str, Any] | None:
    kind = raw.get("kind")
    ts = raw.get("ts")
    if kind == "episode.start":
        return {
            "id": _eid(raw),
            "ts": ts,
            "type": "run_start",
            "title": "任务开始",
            "body": raw.get("instruction") or raw.get("task"),
            "meta": {
                "task": raw.get("task"),
                "seed": raw.get("seed"),
                "mode": raw.get("mode"),
            },
        }
    if kind == "model.response":
        tools = raw.get("tool_calls") or []
        text = (raw.get("text") or "").strip()
        return {
            "id": _eid(raw),
            "ts": ts,
            "type": "assistant",
            "title": f"模型 · 第 {raw.get('turn')} 轮",
            "body": text or None,
            "tool_calls": [
                {
                    "name": t.get("name"),
                    "arguments": _compact_args(t.get("arguments") or {}),
                }
                for t in tools
            ],
            "meta": {"turn": raw.get("turn")},
        }
    if kind == "tool.result":
        result = raw.get("result") if isinstance(raw.get("result"), dict) else {"value": raw.get("result")}
        return {
            "id": _eid(raw),
            "ts": ts,
            "type": "tool_result",
            "title": f"工具结果 · {raw.get('name')}",
            "tool": raw.get("name"),
            "arguments": _compact_args(raw.get("arguments") or {}),
            "result": _compact_result(raw.get("name"), result or {}),
            "ok": _result_ok(result),
        }
    if kind == "tool.gated":
        return {
            "id": _eid(raw),
            "ts": ts,
            "type": "tool_gated",
            "title": f"工具闸拦截 · {raw.get('name')}",
            "tool": raw.get("name"),
            "arguments": _compact_args(raw.get("arguments") or {}),
            "ok": False,
        }
    if kind == "episode.end":
        gt_ok = bool(raw.get("success"))
        agent_ok = raw.get("agent_believes_success")
        # Console free-form instructions often diverge from the scene's GT scorer
        # (e.g. stack yellow-on-blue while task=place_red_in_plate). Prefer camera/agent verify.
        if agent_ok is None:
            display_ok = gt_ok
        else:
            display_ok = bool(agent_ok)
        if display_ok and gt_ok:
            title, body = "指令完成", "验收通过（Agent + 场景 GT）"
        elif display_ok and not gt_ok:
            title, body = (
                "指令完成",
                "自由指令验收通过。场景 YAML 的 GT scorer 未命中（与本条指令无关，可忽略）",
            )
        elif not display_ok and gt_ok:
            title, body = "场景验收通过", "GT 通过；Agent 未确认成功"
        else:
            title, body = "任务结束", (raw.get("reason") or "未达成")
        return {
            "id": _eid(raw),
            "ts": ts,
            "type": "run_end",
            "title": title,
            "success": display_ok,
            "body": body,
            "meta": {
                "success": display_ok,
                "gt_success": gt_ok,
                "steps": raw.get("steps"),
                "turns": raw.get("turns"),
                "agent_believes_success": agent_ok,
                "measure_backend": raw.get("measure_backend"),
            },
        }
    if kind == "console.error":
        return {
            "id": _eid(raw),
            "ts": ts,
            "type": "error",
            "title": "错误",
            "body": str(raw.get("message") or raw.get("error") or "unknown"),
        }
    if kind == "console.status":
        # Lightweight system notes (pause / queue / ready) — not full cards.
        return {
            "id": _eid(raw),
            "ts": ts,
            "type": "note",
            "title": raw.get("title") or "状态",
            "body": raw.get("body"),
            "meta": raw.get("meta") or {},
        }
    # model.request 等噪声不进展示流
    return None


def _eid(raw: dict[str, Any]) -> str:
    return f"{raw.get('ts')}-{raw.get('kind')}-{raw.get('turn', '')}-{raw.get('name', '')}"


def _compact_args(args: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in args.items():
        if k in {"parameters"} and isinstance(v, dict) and not v:
            continue
        if isinstance(v, float):
            out[k] = round(v, 4)
        elif isinstance(v, list) and v and isinstance(v[0], float):
            out[k] = [round(float(x), 4) for x in v]
        else:
            out[k] = v
    return out


def _compact_result(name: str | None, result: dict[str, Any]) -> dict[str, Any]:
    keep = {
        "ok",
        "success",
        "holding",
        "placed",
        "onto",
        "query_text",
        "camera",
        "xyz_base",
        "xyz",
        "confidence",
        "source",
        "xy_error",
        "threshold",
        "gated",
        "reason",
        "ref_id",
        "pixel",
        "pixel_hint",
        "reachable",
        "reachability",
        "ee_error_m",
        "fail_streak",
        "grasped",
        "note",
        "pre_xyz",
        "post_xyz",
        # place_at / push
        "anchor_xyz",
        "from_xyz",
        "to_xyz",
        "delta_applied",
        "stage",
    }
    out: dict[str, Any] = {}
    for k, v in result.items():
        if k not in keep and name not in {"look", "observe_desk"}:
            continue
        if k in {"info", "agent_pos"} and name != "look":
            continue
        if isinstance(v, float):
            out[k] = round(v, 4)
        elif isinstance(v, list) and v and isinstance(v[0], (int, float)):
            out[k] = [round(float(x), 4) for x in v[:6]]
        else:
            out[k] = v
    if name in {"look", "observe_desk"} and "cameras" in result:
        out["cameras"] = result.get("cameras")
    if not out and result:
        # fallback: first few scalar-ish keys
        for k, v in list(result.items())[:6]:
            if k == "info":
                continue
            out[k] = v
    return out


def _result_ok(result: dict[str, Any] | None) -> bool | None:
    if not result:
        return None
    if "ok" in result:
        return bool(result["ok"])
    if "success" in result:
        return bool(result["success"])
    if result.get("gated"):
        return False
    return None
