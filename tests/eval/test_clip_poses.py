import math

import torch

from knockout.eval.checks.clip_poses import (
    foot_up_axis_near_vertical,
    joint_angles_within_generic_ceiling,
    root_xy_within_foot_stance_hull,
)


def test_root_xy_within_foot_stance_hull_passes_when_root_between_feet():
    pos = torch.zeros(1, 3, 3)
    pos[0, 1] = torch.tensor([0.2, 0.2, 0.0])  # "left foot"
    pos[0, 2] = torch.tensor([-0.2, -0.2, 0.0])  # "right foot"
    contacts = torch.ones(1, 3)

    result = root_xy_within_foot_stance_hull(pos, contacts, foot_body_indices=[1, 2], margin=0.05)

    assert result.passed


def test_root_xy_within_foot_stance_hull_fails_when_root_far_outside():
    pos = torch.zeros(1, 3, 3)
    pos[0, 0] = torch.tensor([5.0, 5.0, 0.0])  # root far from both feet
    pos[0, 1] = torch.tensor([0.2, 0.2, 0.0])
    pos[0, 2] = torch.tensor([-0.2, -0.2, 0.0])
    contacts = torch.ones(1, 3)

    result = root_xy_within_foot_stance_hull(pos, contacts, foot_body_indices=[1, 2], margin=0.05)

    assert not result.passed


def test_foot_up_axis_near_vertical_passes_for_upright_foot():
    rot = torch.zeros(2, 2, 4)
    rot[..., 3] = 1.0  # identity quat -> local up == world up
    contacts = torch.ones(2, 2)

    result = foot_up_axis_near_vertical(rot, contacts, foot_body_indices=[1], max_tilt_deg=20.0)

    assert result.passed


def test_foot_up_axis_near_vertical_fails_for_tipped_foot():
    tilt = math.radians(60.0)
    quat_xyzw = torch.tensor([math.sin(tilt / 2), 0.0, 0.0, math.cos(tilt / 2)])
    rot = torch.zeros(2, 2, 4)
    rot[:, 1, :] = quat_xyzw
    rot[:, 0, 3] = 1.0

    contacts = torch.ones(2, 2)

    result = foot_up_axis_near_vertical(rot, contacts, foot_body_indices=[1], max_tilt_deg=20.0)

    assert not result.passed


def test_joint_angles_within_generic_ceiling_passes_within_band():
    dof_pos = torch.full((3, 4), math.radians(90.0))

    result = joint_angles_within_generic_ceiling(
        dof_pos, dof_names=["a", "b", "c", "d"], ceiling_rad=math.radians(150.0)
    )

    assert result.passed


def test_joint_angles_within_generic_ceiling_fails_outside_band():
    dof_pos = torch.zeros(3, 4)
    dof_pos[1, 2] = math.radians(179.0)

    result = joint_angles_within_generic_ceiling(
        dof_pos, dof_names=["a", "b", "c", "d"], ceiling_rad=math.radians(150.0)
    )

    assert not result.passed
    assert "c" in result.evidence["offending_dofs"]
