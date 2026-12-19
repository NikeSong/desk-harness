"""Skill-facing motion notes. These are reasons, not task rules."""

from __future__ import annotations

GRASP_Z_MIN_M = 0.008
GRASP_Z_MAX_M = 0.10

MOTION_NOTES = {
    "comm_fault": (
        "Communication failed while sending or reading joints. "
        "This is not an inverse-kinematics miss. Retry the same motion once; "
        "if the link fails again, stop and report the communication fault."
    ),
    "comm_delay": (
        "Joint readback was late, so the pose may be stale. "
        "Retry the same target once before changing the query or the offset."
    ),
    "ik_unsolved": (
        "Inverse kinematics found no joint solution for this pose. "
        "Move the target closer to the base or lower, then retry."
    ),
    "ik_residual": (
        "Inverse kinematics returned joints whose forward kinematics still miss the target. "
        "Shorten the reach or look for a closer stance, then retry."
    ),
    "joint_limit": (
        "A joint hit its limit before the command was fully issued. "
        "Choose a closer or less extreme pose."
    ),
    "step_limit": (
        "The command was clipped by the per-step joint limit, so the motion may be incomplete. "
        "Retry the same target so the remaining steps can finish."
    ),
    "tracking_stall": (
        "The command was fully issued and the joints did not follow. "
        "This can be a blockage. Inspect the cameras before retrying."
    ),
    "approach_short": (
        "Approach landed a few centimeters short. This is not unreachable. "
        "look(closer) or refine the query, then pick again. Do not add a +x grasp offset yet."
    ),
    "target_lost": (
        "Re-detection before close did not find the same object near the measured pose. "
        "look() or refine the query, then locate and pick again."
    ),
    "grasp_empty": (
        "The jaws closed without a contact cue. The object is not between the jaws. "
        "Locate again and pick from the new center."
    ),
    "ik_disabled": "Inverse kinematics is disabled in this run, so the arm cannot be sent to a Cartesian pose.",
}

