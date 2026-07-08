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


def left_right_sides_not_swapped(
    rigid_body_pos: torch.Tensor,
    body_names: list[str],
    local_pos: torch.Tensor,
    parent_indices: list[int],
    lateral_axis: int = 0,
) -> CheckResult:
    """Detects systematic left/right mirroring (the cross-skeleton retarget
    failure class). For each named pair, the bind-pose lateral-offset sign
    (reconstructed world-frame, see _global_bind_pose_offsets) must match the
    time-averaged world-frame lateral-offset sign. A momentary crossing (real
    motion, e.g. a cross-body punch) doesn't flip a time-average; a
    systematic swap does. Limitation: compares world-frame axes directly, so
    a clip with a large sustained yaw reduces sensitivity -- acceptable as a
    first coarse admission filter."""
    global_bind_pos = _global_bind_pose_offsets(local_pos, parent_indices)
    mismatches: list[str] = []

    for left_name, right_name in LEFT_RIGHT_BODY_PAIRS:
        left_idx = body_names.index(left_name)
        right_idx = body_names.index(right_name)

        bind_left = global_bind_pos[left_idx, lateral_axis].item()
        bind_right = global_bind_pos[right_idx, lateral_axis].item()
        expected_left_greater = bind_left > bind_right

        observed_left = rigid_body_pos[:, left_idx, lateral_axis].mean().item()
        observed_right = rigid_body_pos[:, right_idx, lateral_axis].mean().item()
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
