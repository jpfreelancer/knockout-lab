"""Reflection / handedness / limb-inversion checks -- default ON for any clip
source; only skippable for a soma_subselect source already verified once
through the real Genesis pipeline (see suites/clip_admission.py)."""
from __future__ import annotations

import torch

from knockout.eval.result import CheckResult

LEFT_RIGHT_BODY_PAIRS = [
    ("LeftShoulder", "RightShoulder"),
    ("LeftHand", "RightHand"),
    ("LeftLeg", "RightLeg"),
    ("LeftFoot", "RightFoot"),
]


def _global_bind_pose_offsets(local_pos: torch.Tensor, parent_indices: list[int]) -> torch.Tensor:
    """KinematicInfo.local_pos is PARENT-relative (the FK step is
    parent_global_pos + parent_global_rot @ local_pos[i], confirmed against
    pose_lib.py's FK implementation) -- it is near-zero for most distal
    bodies (e.g. LeftFoot relative to LeftShin carries no lateral offset;
    the real lateral separation lives on LeftLeg, higher up the chain).
    Comparing it directly against a world-frame position, as an earlier
    version of this check did, silently compares incommensurate frames and
    was confirmed wrong empirically on the real soma23 rig. At the bind
    pose (dof_pos == 0), every joint rotation is identity, so the true
    world-frame bind offset is exactly the cumulative sum of local_pos up
    each body's parent chain -- verified to match the independent
    fk_batch_mjcf_with_velocities oracle bit-for-bit. body_names/
    parent_indices are topologically ordered parent-before-child (soma23
    rig, confirmed), so a single forward pass suffices."""
    global_offsets = torch.zeros_like(local_pos)
    for body_idx, parent_idx in enumerate(parent_indices):
        if parent_idx == -1:
            global_offsets[body_idx] = local_pos[body_idx]
        else:
            global_offsets[body_idx] = global_offsets[parent_idx] + local_pos[body_idx]
    return global_offsets


def _extract_yaw(root_rot_xyzw: torch.Tensor) -> torch.Tensor:
    """Yaw (rotation about world Z) from an xyzw quaternion, via the
    standard closed-form quaternion-to-yaw formula -- independent of any
    per-body hinge decomposition. Only yaw is removed, not the full 3D
    orientation: "heading-relative" here means the character's facing
    direction, and this check's bind-pose comparison already assumes
    near-zero sustained pitch/roll (upright locomotion)."""
    x, y, z, w = root_rot_xyzw.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _heading_relative_xy(
    body_pos_xy: torch.Tensor, root_pos_xy: torch.Tensor, yaw: torch.Tensor
) -> torch.Tensor:
    """Rotates a body's world-XY offset from the root into the root's own
    facing frame by undoing yaw -- training-pipeline-design.md Sec 5.1
    bucket 1's fix: a yawed/walking character's left-right separation
    rotates into a different world axis every frame; comparing in this
    frame instead makes the comparison invariant to which way the
    character happens to be facing."""
    relative = body_pos_xy - root_pos_xy
    cos_yaw, sin_yaw = torch.cos(-yaw), torch.sin(-yaw)
    x = relative[..., 0] * cos_yaw - relative[..., 1] * sin_yaw
    y = relative[..., 0] * sin_yaw + relative[..., 1] * cos_yaw
    return torch.stack([x, y], dim=-1)


def left_right_sides_not_swapped(
    rigid_body_pos: torch.Tensor,
    root_rot: torch.Tensor,
    body_names: list[str],
    local_pos: torch.Tensor,
    parent_indices: list[int],
    root_body_index: int = 0,
    lateral_axis: int = 0,
) -> CheckResult:
    """Detects systematic left/right mirroring (the cross-skeleton retarget
    failure class). For each named pair, the bind-pose lateral-offset sign
    (reconstructed world-frame, see _global_bind_pose_offsets) must match
    the time-averaged HEADING-RELATIVE lateral-offset sign (root yaw
    removed, see _heading_relative_xy) -- comparing in a fixed world frame
    is blind to a yawed/walking character, whose separation rotates into a
    different world axis every frame. A momentary crossing (real motion,
    e.g. a cross-body punch) doesn't flip a time-average; a systematic
    swap does."""
    global_bind_pos = _global_bind_pose_offsets(local_pos, parent_indices)
    yaw = _extract_yaw(root_rot)
    root_pos_xy = rigid_body_pos[:, root_body_index, :2]
    mismatches: list[str] = []

    for left_name, right_name in LEFT_RIGHT_BODY_PAIRS:
        left_idx = body_names.index(left_name)
        right_idx = body_names.index(right_name)

        bind_left = global_bind_pos[left_idx, lateral_axis].item()
        bind_right = global_bind_pos[right_idx, lateral_axis].item()
        expected_left_greater = bind_left > bind_right

        left_heading_relative = _heading_relative_xy(rigid_body_pos[:, left_idx, :2], root_pos_xy, yaw)
        right_heading_relative = _heading_relative_xy(rigid_body_pos[:, right_idx, :2], root_pos_xy, yaw)
        observed_left = left_heading_relative[:, lateral_axis].mean().item()
        observed_right = right_heading_relative[:, lateral_axis].mean().item()
        observed_left_greater = observed_left > observed_right

        if expected_left_greater != observed_left_greater:
            mismatches.append(f"{left_name}/{right_name}")

    return CheckResult(
        name="left_right_sides_not_swapped",
        passed=len(mismatches) == 0,
        backend="none",
        evidence={"mismatched_pairs": mismatches},
        threshold={"lateral_axis": lateral_axis},
    )
