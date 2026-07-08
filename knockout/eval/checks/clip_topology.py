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


def left_right_sides_not_swapped(
    rigid_body_pos: torch.Tensor,
    body_names: list[str],
    local_pos: torch.Tensor,
    lateral_axis: int = 0,
) -> CheckResult:
    """Detects systematic left/right mirroring (the cross-skeleton retarget
    failure class). For each named pair, the bind-pose lateral-offset sign
    (KinematicInfo.local_pos) must match the time-averaged world-frame
    lateral-offset sign. A momentary crossing (real motion, e.g. a cross-body
    punch) doesn't flip a time-average; a systematic swap does. Limitation:
    compares world-frame axes directly, so a clip with a large sustained yaw
    reduces sensitivity -- acceptable as a first coarse admission filter."""
    mismatches: list[str] = []

    for left_name, right_name in LEFT_RIGHT_BODY_PAIRS:
        left_idx = body_names.index(left_name)
        right_idx = body_names.index(right_name)

        bind_left = local_pos[left_idx, lateral_axis].item()
        bind_right = local_pos[right_idx, lateral_axis].item()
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
