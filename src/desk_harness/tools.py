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
            "Pass a natural-language query describing what YOU see "
            "(e.g. 'white bowl with lid', 'the green cube on the left'). "
            "If automatic grounding is ambiguous, pass pixel_hint [u,v] or box_hint_xywh "
            "from the camera image you were shown — this is the preferred disambiguation path. "
            "For grasp metrology prefer camera='front'. Wrist is for inspection; pick must use front pixels."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Open vocabulary object description (not limited to color names).",
                },
                "camera": {
                    "type": "string",
                    "enum": ["front", "wrist"],
                    "default": "front",
                    "description": "Prefer front for XYZ used by pick. Wrist OK for look-only measure.",
                },
                "pixel_hint": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": "Optional [u,v] pixel in the named camera image pointing at the object.",
                },
                "box_hint_xywh": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "Optional [x,y,w,h] box in camera pixels.",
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
            "Wrist cam sits above the jaws — do not aim by centering the object in the wrist view. "
            "For the thin cyan plate/box/lid, use grasp_mode='rim' and put pixel_hint on the RIM edge "
            "(center top-grasp only skims the dish)."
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
                    "description": "[u,v] in the FRONT camera image only.",
                },
                "box_hint_xywh": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                },
                "grasp_mode": {
                    "type": "string",
                    "enum": ["auto", "top", "rim"],
                    "default": "auto",
                    "description": (
                        "auto: rim for plate/盒/盖/edge words, else top. "
                        "rim: pinch thin dish edge. top: cube-style center grasp."
                    ),
                },
            },
            "required": ["query"],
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
                    "description": "Locate this object/plate as the planar anchor when xy_m is omitted.",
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
                    "description": "Optional place height (m). Default ~table + cube half-height.",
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
            "Score the current instruction from measured cube positions (not scene YAML GT). "
            "For line / S layouts returns success plus metrics/positions. "
            "Call this after arranging; if success is false, adjust and verify again before done."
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
