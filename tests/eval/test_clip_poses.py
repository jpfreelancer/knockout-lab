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

    result = root_xy_within_foot_stance_hull(pos, contacts, foot_groups=[[1], [2]], margin=0.05)

    assert result.passed


def test_root_xy_within_foot_stance_hull_fails_when_root_far_outside():
    pos = torch.zeros(1, 3, 3)
    pos[0, 0] = torch.tensor([5.0, 5.0, 0.0])  # root far from both feet
    pos[0, 1] = torch.tensor([0.2, 0.2, 0.0])
    pos[0, 2] = torch.tensor([-0.2, -0.2, 0.0])
    contacts = torch.ones(1, 3)

    result = root_xy_within_foot_stance_hull(pos, contacts, foot_groups=[[1], [2]], margin=0.05)

    assert not result.passed


def test_root_xy_within_foot_stance_hull_exempts_single_foot_with_two_planted_sub_bodies():
    """Regression test: a single stance foot labeled planted via BOTH its
    Foot and ToeBase sub-bodies must NOT be treated as two-foot double
    support. Root sits naturally between the (absent) other foot and this
    one, so the old body-count check flagged every clean single-support
    walk frame as an imbalance -- confirmed on soma23_bones_seed_mini.pt
    motion 9, frames 88-89/180-181 (docs/superpowers/specs/
    2026-07-10-clip-admission-gate-results.md Phase 4)."""
    pos = torch.zeros(1, 5, 3)
    pos[0, 0] = torch.tensor([0.5, 0.0, 0.0])  # root, between where two feet WOULD be
    pos[0, 1] = torch.tensor([0.0, 0.0, 0.0])  # LeftFoot -- the only planted foot
    pos[0, 2] = torch.tensor([0.05, 0.02, 0.0])  # LeftToeBase -- same foot, tiny offset
    pos[0, 3] = torch.tensor([5.0, 5.0, 0.0])  # RightFoot -- swinging, far away
    pos[0, 4] = torch.tensor([5.1, 5.1, 0.0])  # RightToeBase -- swinging, far away
    contacts = torch.zeros(1, 5)
    contacts[0, 1] = 1.0  # LeftFoot planted
    contacts[0, 2] = 1.0  # LeftToeBase planted (same physical foot)
    contacts[0, 3] = 0.0  # RightFoot in swing
    contacts[0, 4] = 0.0  # RightToeBase in swing

    result = root_xy_within_foot_stance_hull(
        pos, contacts, foot_groups=[[1, 2], [3, 4]], margin=0.05
    )

    assert result.passed
    assert result.evidence["num_offending"] == 0


def test_root_xy_within_foot_stance_hull_still_fails_with_two_distinct_feet_planted():
    """Two DIFFERENT physical feet planted (double support) with the root
    genuinely outside their hull must still fail -- the fix must not turn
    this check into a no-op."""
    pos = torch.zeros(1, 5, 3)
    pos[0, 0] = torch.tensor([5.0, 5.0, 0.0])  # root far from both feet
    pos[0, 1] = torch.tensor([0.2, 0.2, 0.0])  # LeftFoot
    pos[0, 2] = torch.tensor([0.22, 0.18, 0.0])  # LeftToeBase
    pos[0, 3] = torch.tensor([-0.2, -0.2, 0.0])  # RightFoot
    pos[0, 4] = torch.tensor([-0.22, -0.18, 0.0])  # RightToeBase
    contacts = torch.ones(1, 5)

    result = root_xy_within_foot_stance_hull(
        pos, contacts, foot_groups=[[1, 2], [3, 4]], margin=0.05
    )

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


def test_foot_up_axis_near_vertical_default_threshold_admits_push_off_tilt():
    """Regression test: a toe that stays labeled planted through the final
    push-off frame before liftoff legitimately tilts well past 20deg (a
    real human gait mechanic, not a defect) -- confirmed on
    soma23_bones_seed_mini.pt motion 2 (28.1deg, RightToeBase, frame 41,
    the last in-contact frame before swing) and motion 4 (26.7deg,
    RightToeBase, frame 66), both immediately followed by contact dropping
    to 0 (docs/superpowers/specs/2026-07-10-clip-admission-gate-results.md
    Phase 4). The default threshold must admit this without an explicit
    override."""
    tilt = math.radians(28.1)
    quat_xyzw = torch.tensor([math.sin(tilt / 2), 0.0, 0.0, math.cos(tilt / 2)])
    rot = torch.zeros(1, 2, 4)
    rot[:, 1, :] = quat_xyzw
    rot[:, 0, 3] = 1.0
    contacts = torch.ones(1, 2)

    result = foot_up_axis_near_vertical(rot, contacts, foot_body_indices=[1])

    assert result.passed


def test_foot_up_axis_near_vertical_still_fails_for_gross_defect_past_push_off_range():
    """A tilt far beyond any plausible push-off angle (motion 1's measured
    43.8-108.99deg on a foot the contact label calls planted, alongside
    that clip's already-flagged self-penetration) must still fail even
    after relaxing the threshold for legitimate push-off."""
    tilt = math.radians(75.0)
    quat_xyzw = torch.tensor([math.sin(tilt / 2), 0.0, 0.0, math.cos(tilt / 2)])
    rot = torch.zeros(1, 2, 4)
    rot[:, 1, :] = quat_xyzw
    rot[:, 0, 3] = 1.0
    contacts = torch.ones(1, 2)

    result = foot_up_axis_near_vertical(rot, contacts, foot_body_indices=[1])

    assert not result.passed


def test_joint_angles_within_generic_ceiling_uses_commanded_reference_not_readback():
    """Genesis PD may clamp impossible commanded angles; ceiling must read reference."""
    replayed_dof = torch.zeros(3, 4)
    reference_dof = replayed_dof.clone()
    reference_dof[1, 2] = math.radians(179.0)

    replay_pass = joint_angles_within_generic_ceiling(
        replayed_dof, dof_names=["a", "b", "c", "d"], ceiling_rad=math.radians(150.0)
    )
    ref_fail = joint_angles_within_generic_ceiling(
        reference_dof, dof_names=["a", "b", "c", "d"], ceiling_rad=math.radians(150.0)
    )

    assert replay_pass.passed
    assert not ref_fail.passed
    assert "c" in ref_fail.evidence["offending_dofs"]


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
