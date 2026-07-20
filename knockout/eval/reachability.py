"""Open-loop BeyondMimic PD reachability helpers.

Library only — Genesis stepping lives in tools/eval/check_clip_reachability.py.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor

GT_PASS_MAX_M = 0.45
ANCHOR_FALL_THRESHOLD_M = 0.25


def bm_action_from_dof_targets(
    target_dof_pos: Tensor,
    pd_action_offset: Tensor,
    action_scale: Tensor,
) -> Tensor:
    """Invert bm_pd_action: action = (target - offset) / scale."""
    return (target_dof_pos - pd_action_offset) / action_scale


def reachability_verdict(
    mean_relative_body_pos: float,
    max_anchor_height_error: float,
    *,
    rel_pass_max: float = GT_PASS_MAX_M,
    fall_threshold: float = ANCHOR_FALL_THRESHOLD_M,
) -> str:
    """Design D1 read: followable iff relative gait error < gate and anchor stays within band."""
    if max_anchor_height_error > fall_threshold:
        return "unreachable"
    if mean_relative_body_pos >= rel_pass_max:
        return "unreachable"
    return "followable"


@dataclass
class ReachabilityReport:
    motion_file: str
    num_frames: int
    steps_per_frame: int
    mean_gt_error: float
    max_gt_error: float
    mean_relative_body_pos: float
    max_anchor_height_error: float
    fell: bool
    verdict: str
    contacts: dict[str, Any]
    anchor_band: dict[str, Any]
    backend: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
