from __future__ import annotations

from typing import Any

# Schema for vision-capable Robot Use Agents. No raw joint APIs.
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "observe_desk",
        "description": "Summarize proprioception and available cameras. Vision models also receive live camera images in the chat.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "locate",
        "description": (
            "Ground and measure an object from robot cameras. "
            "Pass a natural-language query describing what YOU see. "
            "Always pass pixel_hint [u,v] in the attached FRONT image (the caption states its width×height; "
            "origin top-left). Do NOT rescale — harness maps those pixels onto the camera. "
            "Out-of-range hints fail with pixel_hint_out_of_bounds. camera must be 'front'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Open vocabulary description of the object you see."
                    ),
                },
                "camera": {
                    "type": "string",
                    "enum": ["front", "wrist"],
                    "default": "front",
                    "description": "Must be front. The attached image is the main camera only.",
                },
                "pixel_hint": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": (
                        "[u,v] in the attached FRONT image (see its caption for width×height). "
                        "Do not rescale. Must land on the object, not empty table."
                    ),
                },
                "box_hint_xywh": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "Optional [x,y,w,h] box in camera pixels (same resolution as pixel_hint).",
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
            "Pick the object described by query (and optional pixel_hint from the FRONT image). "
            "Uses measured XYZ + IK to the JAW TIP (TCP), not the wrist camera. "
            "pixel_hint MUST be FRONT-camera pixels (never wrist/raised). "
            "The wrist camera sits above the jaws — do not aim by centering the object under that lens. "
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
                    "description": "Must be front. wrist/raised pixels are rejected with a clear error.",
                },
                "pixel_hint": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": (
                        "[u,v] in the attached FRONT image. Do not rescale; harness maps to the camera."
                    ),
                },
                "box_hint_xywh": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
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
        "description": "Place the held object onto the target described by query (optional pixel_hint).",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "pixel_hint": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                },
                "box_hint_xywh": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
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
                "pixel_hint": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": "Optional [u,v] for anchoring via camera.",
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
                },
                "box_hint_xywh": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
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
