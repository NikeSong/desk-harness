from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# Schema for vision-capable Robot Use Agents. No raw joint APIs.
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "observe_desk",
        "description": (
            "Summarize proprioception, camera poses, TCP pose, and tool_usage "
            "(each tool's call count, last call time, and duration). "
            "Vision models also receive live camera images in the chat."
        ),
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "locate",
        "description": (
            "Find an object with open-vocabulary detection and measure its center, XYZ, and size. "
            "Pass a short visual query of what YOU see. When several objects could match, also pass "
            "pixel_hint=[u,v] on the intended object in the FRONT image you were shown. "
            "The hint selects the detector box, or measures that pixel if detection misses. "
            "When the wrist camera also sees the object, XYZ is the two-camera 3D center. "
            "Otherwise XYZ is the table-plane point. camera must be 'front'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Short open-vocabulary description of the object you see.",
                },
                "camera": {
                    "type": "string",
                    "enum": ["front", "wrist"],
                    "default": "front",
                    "description": "Must be front for table measurement.",
                },
                "pixel_hint": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": "FRONT pixel [u,v] on the object, in the image you were shown.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "measure_size",
        "description": (
            "Measure an object's size from its detected box. "
            "Pass the same short visual query used for locate, and pixel_hint when the query is ambiguous. "
            "length and width are the table footprint. Full silhouette height is unknown. "
            "center_height_m is returned when the wrist camera also sees the object."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Short open-vocabulary description of the object you see.",
                },
                "camera": {
                    "type": "string",
                    "enum": ["front"],
                    "default": "front",
                },
                "pixel_hint": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": "FRONT pixel [u,v] on the object, in the image you were shown.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "look",
        "description": "Move for a better view, then re-observe (use when occluded or low confidence).",
        "parameters": {
            "type": "object",
            "properties": {
                "direction": {
                    "type": "string",
                    "enum": ["left", "right", "closer", "home"],
                    "default": "home",
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "pick",
        "description": (
            "Pick the object described by query. "
            "YOLO-World finds the box center; if both cameras see it, harness uses the stereo 3D center "
            "and the measured size, then moves the JAW TIP (TCP). After close, a contact cue reports "
            "whether the jaws caught something. Motion faults return distinct reasons such as "
            "ik_unsolved, comm_fault, or grasp_empty. Pass pixel_hint when the query could hit the wrong object. "
            "camera must be front. "
            "Optional offset_xy_m=[dx,dy] corrects a fixed visual bias (also stored for later picks); "
            "prefer set_grasp_offset after a visual miss, then pick again."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "camera": {
                    "type": "string",
                    "enum": ["front"],
                    "default": "front",
                    "description": "Must be front. wrist/raised is rejected with a clear error.",
                },
                "offset_xy_m": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": (
                        "Optional [dx,dy] meters added to TCP (and saved as session offset). "
                        "+x = farther from base. Use after seeing a fixed short/long miss."
                    ),
                },
                "pixel_hint": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": "FRONT pixel [u,v] on the object to pick, in the image you were shown.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "set_grasp_offset",
        "description": (
            "After a failed pick, estimate the FIXED XY miss from FRONT/WRIST images and store it "
            "for the rest of this run. Next pick TCP = measure + this offset. "
            "Example: jaws stopped ~3cm short of the plug → offset_xy_m=[0.03, 0]. "
            "Do not keep retrying the same zero-offset pick — the bias rarely changes mid-episode."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "offset_xy_m": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": "[dx,dy] meters in robot base frame. +x away from base.",
                },
                "thought": {
                    "type": "string",
                    "description": "What you saw (e.g. 'wrist: plug 3cm beyond open jaws').",
                },
                "replace": {
                    "type": "boolean",
                    "default": True,
                    "description": "True=set absolute offset; false=add to current session offset.",
                },
            },
            "required": ["offset_xy_m"],
            "additionalProperties": False,
        },
    },
    {
        "name": "place",
        "description": (
            "Place the held object onto the target described by query. "
            "Pass pixel_hint when the query could match the wrong object."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "pixel_hint": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": "FRONT pixel [u,v] on the place target, in the image you were shown.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "plan",
        "description": (
            "Optional scratchpad for YOUR own multi-step design (arrangement, order, fallback). "
            "Write the plan yourself — the harness does not provide task-specific layouts. "
            "Call before long sequences; returns the stored plan for later turns."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "thought": {
                    "type": "string",
                    "description": "Your design / checklist / coordinates you chose (free text).",
                },
            },
            "required": ["thought"],
            "additionalProperties": False,
        },
    },
    {
        "name": "place_at",
        "description": (
            "Place the held object at a free desk pose (not only stack onto another object center). "
            "Prefer xy_m=[x,y] absolute desk coords, or anchor_query + optional offset_xy_m=[dx,dy]. "
            "Out-of-reach xy is auto-pulled toward the workspace when possible. Requires holding."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "xy_m": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": "Absolute desk [x,y] in meters (same frame as robot). Wins over anchor.",
                },
                "anchor_query": {
                    "type": "string",
                    "description": "Locate this object as the planar anchor when xy_m is omitted.",
                },
                "offset_xy_m": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": "Planar offset from anchor in meters; default [0,0] = above anchor.",
                },
                "z_m": {
                    "type": "number",
                    "description": "Optional place height in meters.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "push",
        "description": (
            "Gently translate an object on the table without grasping "
            "(closed/light-contact gripper slide). Prefer for short nudges instead of pick+place. "
            "Pass direction_xy or delta_xy_m as [dx,dy] meters; |delta| capped at 0.06 m."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "direction_xy": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": "Push displacement [dx,dy] in meters (alias of delta_xy_m).",
                },
                "delta_xy_m": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": "Push displacement [dx,dy] in meters; preferred name.",
                },
                "pixel_hint": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": "FRONT pixel [u,v] on the object to push, in the image you were shown.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "gesture",
        "description": "Named gesture without free joint inventing.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": ["home", "wave", "open_gripper", "close_gripper"]}
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "verify_task",
        "description": (
            "There is no built-in task checker. Look at the cameras and call done yourself."
        ),
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "done",
        "description": (
            "End the episode. For free-form layouts, only reports success when a prior "
            "verify_task returned success=true. Otherwise the run counts as failure."
        ),
        "parameters": {
            "type": "object",
            "properties": {"reason": {"type": "string"}},
            "additionalProperties": False,
        },
    },
]

ALLOWED_TOOLS = {t["name"] for t in TOOL_SCHEMAS}

# Used when config/tools.yaml is absent. YAML overrides these flags.
DEFAULT_TOOL_EXECUTION: dict[str, dict[str, bool]] = {
    "observe_desk": {"serial": True, "parallel": True},
    "locate": {"serial": True, "parallel": True},
    "measure_size": {"serial": True, "parallel": True},
    "look": {"serial": True, "parallel": False},
    "pick": {"serial": True, "parallel": False},
    "set_grasp_offset": {"serial": True, "parallel": False},
    "place": {"serial": True, "parallel": False},
    "plan": {"serial": True, "parallel": False},
    "place_at": {"serial": True, "parallel": False},
    "push": {"serial": True, "parallel": False},
    "gesture": {"serial": True, "parallel": False},
    "verify_task": {"serial": True, "parallel": True},
    "done": {"serial": True, "parallel": False},
}


def load_tool_execution(path: Path | None = None) -> dict[str, dict[str, bool]]:
    """Per-tool serial/parallel flags. Missing tools stay serial-only."""
    merged = {name: dict(flags) for name, flags in DEFAULT_TOOL_EXECUTION.items()}
    cfg_path = path
    if cfg_path is None:
        cfg_path = Path(__file__).resolve().parents[2] / "config" / "tools.yaml"
    if cfg_path.is_file():
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        tools = raw.get("tools") if isinstance(raw, dict) else None
        if isinstance(tools, dict):
            for name, flags in tools.items():
                if not isinstance(flags, dict):
                    continue
                base = merged.get(str(name), {"serial": True, "parallel": False})
                merged[str(name)] = {
                    "serial": bool(flags.get("serial", base.get("serial", True))),
                    "parallel": bool(flags.get("parallel", base.get("parallel", False))),
                }
    return merged


def tool_supports_parallel(name: str, execution: dict[str, dict[str, bool]] | None = None) -> bool:
    flags = (execution or load_tool_execution()).get(str(name)) or {}
    return bool(flags.get("parallel"))


def batch_execution_mode(
    names: list[str],
    execution: dict[str, dict[str, bool]] | None = None,
) -> str:
    """Parallel only when the turn has several calls and every call allows it."""
    if len(names) < 2:
        return "serial"
    cfg = execution or load_tool_execution()
    if all(tool_supports_parallel(name, cfg) for name in names):
        return "parallel"
    return "serial"
