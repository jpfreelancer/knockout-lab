"""Stand/idle membership predicate: root nearly stationary, low DOF speed, feet
planted most of the clip. Independent of the physical clip-admission suite; the
stand set is the intersection of the two (recorded per clip)."""
from __future__ import annotations

from dataclasses import dataclass

import torch

_FOOT_BODIES = ("LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase")
_MAX_ROOT_TRAVEL_M = 0.25
_MAX_MEAN_DOF_SPEED = 0.75
_MIN_PLANTED_FRACTION = 0.80


@dataclass(frozen=True)
class StandMembership:
    is_member: bool
    root_travel_m: float
    mean_dof_speed: float
    planted_fraction: float


def stand_membership(
    rigid_body_pos: torch.Tensor,
    dof_pos: torch.Tensor,
    contacts: torch.Tensor,
    body_names: list[str],
    dt: float,
) -> StandMembership:
    root_xy = rigid_body_pos[:, 0, :2]
    root_travel = float((root_xy - root_xy[0]).norm(dim=-1).max())

    dof_speed = (dof_pos[1:] - dof_pos[:-1]).abs() / dt
    mean_dof_speed = float(dof_speed.mean()) if dof_pos.shape[0] > 1 else 0.0

    foot_idx = [body_names.index(b) for b in _FOOT_BODIES if b in body_names]
    per_frame_planted = contacts[:, foot_idx].any(dim=-1)
    planted_fraction = float(per_frame_planted.float().mean())

    is_member = (
        root_travel <= _MAX_ROOT_TRAVEL_M
        and mean_dof_speed <= _MAX_MEAN_DOF_SPEED
        and planted_fraction >= _MIN_PLANTED_FRACTION
    )
    return StandMembership(is_member, root_travel, mean_dof_speed, planted_fraction)
