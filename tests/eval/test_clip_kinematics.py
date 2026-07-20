import math

import torch

from knockout.eval.checks.clip_kinematics import (
    bone_length_invariant,
    finite_motion_data,
    foot_slide_within_bound,
    load_fidelity_to_reference,
    reference_contacts_feet_alternate,
    reference_contacts_nonempty_stance,
)


def _contacts(t: int, n_bodies: int, left: list[int], right: list[int], pattern: str) -> torch.Tensor:
    """pattern: 'L'/'R'/'B'/'N' per frame — left / right / both / none."""
    c = torch.zeros(t, n_bodies)
    for i, ch in enumerate(pattern):
        if ch in ("L", "B"):
            for j in left:
                c[i, j] = 1.0
        if ch in ("R", "B"):
            for j in right:
                c[i, j] = 1.0
    return c


def test_nonempty_stance_passes_when_any_foot_planted():
    left, right = [0], [1]
    c = _contacts(4, 2, left, right, "LRLR")
    r = reference_contacts_nonempty_stance(c, left, right)
    assert r.passed


def test_nonempty_stance_fails_when_all_airborne():
    left, right = [0], [1]
    c = _contacts(4, 2, left, right, "NNNN")
    r = reference_contacts_nonempty_stance(c, left, right)
    assert not r.passed


def test_feet_alternate_passes_on_walk_pattern():
    left, right = [0], [1]
    c = _contacts(8, 2, left, right, "LRLRLRLR")
    r = reference_contacts_feet_alternate(c, left, right, min_switches=2)
    assert r.passed
    assert r.evidence["stance_switches"] >= 2


def test_feet_alternate_fails_on_double_support_only():
    left, right = [0], [1]
    c = _contacts(8, 2, left, right, "BBBBBBBB")
    r = reference_contacts_feet_alternate(c, left, right, min_switches=2)
    assert not r.passed


def _straight_chain_positions(num_frames: int, bone_length: float = 0.4) -> torch.Tensor:
    """3-body chain: root(0) -> body1(1) -> body2(2), static, bone_length apart along +x."""
    pos = torch.zeros(num_frames, 3, 3)
    pos[:, 1, 0] = bone_length
    pos[:, 2, 0] = 2 * bone_length
    return pos


def test_finite_motion_data_passes_on_clean_tensors():
    pos = _straight_chain_positions(3)
    rot = torch.zeros(3, 3, 4)
    rot[..., 3] = 1.0
    dof = torch.zeros(3, 2)

    assert finite_motion_data(pos, rot, dof).passed


def test_finite_motion_data_fails_on_nan_in_gts():
    pos = _straight_chain_positions(3)
    pos[1, 2, 0] = float("nan")
    rot = torch.zeros(3, 3, 4)
    rot[..., 3] = 1.0
    dof = torch.zeros(3, 2)

    assert not finite_motion_data(pos, rot, dof).passed


def test_finite_motion_data_fails_on_nan_lrs_slice():
    pos = _straight_chain_positions(3)
    rot = torch.zeros(3, 3, 4)
    rot[..., 3] = 1.0
    dof = torch.zeros(3, 2)
    lrs = torch.zeros(3, 3, 4)
    lrs[..., 3] = 1.0
    lrs[1, 0, 0] = float("nan")

    result = finite_motion_data(pos, rot, dof, local_rigid_body_rot=lrs)

    assert not result.passed
    assert result.evidence["lrs_finite"] is False


def test_finite_motion_data_fails_on_non_finite_decoded_dof():
    pos = _straight_chain_positions(3)
    rot = torch.zeros(3, 3, 4)
    rot[..., 3] = 1.0
    dof = torch.zeros(3, 2)
    decoded = torch.zeros(3, 2)
    decoded[0, 1] = float("inf")

    result = finite_motion_data(pos, rot, dof, decoded_dof_pos=decoded)

    assert not result.passed
    assert result.evidence["decoded_dof_pos_finite"] is False


def test_bone_length_invariant_passes_on_rigid_chain():
    pos = _straight_chain_positions(5)

    result = bone_length_invariant(pos, parent_indices=[-1, 0, 1], tol=0.02)

    assert result.passed


def test_bone_length_invariant_fails_on_stretched_limb():
    pos = _straight_chain_positions(5)
    pos[3, 2, 0] += 0.5  # stretch the second bone at frame 3

    result = bone_length_invariant(pos, parent_indices=[-1, 0, 1], tol=0.02)

    assert not result.passed
    assert 2 in result.evidence["offending_body_indices"]


def test_foot_slide_within_bound_passes_when_planted_foot_is_static():
    pos = _straight_chain_positions(4)  # body 2 plays the "foot"
    contacts = torch.zeros(4, 3)
    contacts[:, 2] = 1.0

    result = foot_slide_within_bound(pos, contacts, foot_body_indices=[2], tol=0.03)

    assert result.passed


def test_foot_slide_within_bound_fails_when_planted_foot_moves():
    pos = _straight_chain_positions(4)
    pos[2, 2, 1] += 0.1  # sideways slide while still labeled planted
    contacts = torch.zeros(4, 3)
    contacts[:, 2] = 1.0

    result = foot_slide_within_bound(pos, contacts, foot_body_indices=[2], tol=0.03)

    assert not result.passed


def test_robust_planted_mask_drops_implausible_swing_foot_labels():
    from knockout.eval.checks.clip_kinematics import robust_planted_mask

    # 3 frames, 1 body labeled planted throughout, but it jumps 2m between
    # frames 0->1 -- far beyond any physically-plausible planted-foot speed
    # (a real mislabeled swing foot on the shipped BONES-SEED mini clip
    # measured 5.7 m/frame at 30fps, i.e. 171 m/s).
    pos = torch.zeros(3, 1, 3)
    pos[1, 0, 0] = 2.0
    pos[2, 0, 0] = 2.0
    contacts = torch.ones(3, 1)

    mask = robust_planted_mask(pos, contacts, foot_body_indices=[0], max_displacement_m_per_frame=0.5)

    assert not mask[0, 0]
    assert not mask[1, 0]
    assert mask[2, 0]  # frame 1->2 has zero displacement -- stays planted


def test_robust_planted_mask_keeps_genuinely_planted_labels():
    from knockout.eval.checks.clip_kinematics import robust_planted_mask

    pos = torch.zeros(3, 1, 3)  # static, in contact throughout
    contacts = torch.ones(3, 1)

    mask = robust_planted_mask(pos, contacts, foot_body_indices=[0], max_displacement_m_per_frame=0.5)

    assert mask.all()


def _single_ball_joint_hinge_axes_map() -> dict[int, torch.Tensor]:
    """One body (index 1) with 3 orthogonal hinges (x, y, z) -- soma23's
    actual per-body joint convention (every body in the MJCF has exactly 3
    hinges, confirmed by direct read of soma23_humanoid.xml)."""
    axes = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    return {1: axes}


def test_load_fidelity_to_reference_passes_within_tolerance():
    hinge_axes_map = _single_ball_joint_hinge_axes_map()
    replayed = torch.zeros(3, 3)
    reference = replayed + 1e-4

    result = load_fidelity_to_reference(replayed, reference, hinge_axes_map, tol=1e-2)

    assert result.passed


def test_load_fidelity_to_reference_fails_outside_tolerance():
    hinge_axes_map = _single_ball_joint_hinge_axes_map()
    replayed = torch.zeros(3, 3)
    reference = replayed.clone()
    reference[1, 0] = 0.5

    result = load_fidelity_to_reference(replayed, reference, hinge_axes_map, tol=1e-2)

    assert not result.passed


def test_load_fidelity_to_reference_passes_on_equivalent_hinge_triple_at_gimbal_boundary():
    """The exact bug from training-pipeline-design.md Sec 5.1 bucket 2:
    (roll, pitch, yaw) and (roll+pi, pi-pitch, yaw+pi) compose to the
    IDENTICAL rotation under soma23's Rx@Ry@Rz per-body 3-hinge convention
    (verified numerically against pose_lib.py's own composition order --
    see this plan's Task 4 preamble), but differ by ~pi element-wise. The
    OLD raw-angle comparison would report this as a huge error for an
    identical pose; the orientation-space comparison must not."""
    hinge_axes_map = _single_ball_joint_hinge_axes_map()
    roll, pitch, yaw = 0.4, 0.6, 0.3
    replayed = torch.tensor([[roll, pitch, yaw]])
    reference = torch.tensor([[roll + math.pi, math.pi - pitch, yaw + math.pi]])

    result = load_fidelity_to_reference(replayed, reference, hinge_axes_map, tol=1e-2)

    assert result.passed, result.evidence
    raw_diff = (replayed - reference).abs().max().item()
    assert raw_diff > 1.0  # documents that the old raw-angle comparison would have failed loudly


def test_self_penetration_passes_for_realistic_foot_stance_with_tightened_box_radius():
    """Reproduces the exact false-positive from training-pipeline-design.md
    Sec 5.1 bucket 1 using soma23's real foot box half-extents
    (size=[0.075, 0.045, 0.028]): at a normal 0.10m feet-together stance
    separation, the OLD largest-half-extent radius (0.075 each) computes
    bound = 0.8*(0.075+0.075) = 0.12 > 0.10 -- a false self-penetration.
    The tightened geometric-mean radius (~0.0455 each) computes
    bound = 0.8*(0.0455+0.0455) = 0.0728 < 0.10 -- correctly passes."""
    from knockout.eval.checks.clip_kinematics import self_penetration_within_bound

    rigid_body_pos = torch.tensor([[[0.0, 0.0, 0.0], [0.10, 0.0, 0.0]]])
    body_names = ["RightFoot", "LeftFoot"]
    parent_indices = [-1, -1]
    tightened_radii = {"RightFoot": 0.04555, "LeftFoot": 0.04555}

    result = self_penetration_within_bound(
        rigid_body_pos, body_names, parent_indices, tightened_radii, mjcf_exclude_pairs=set()
    )

    assert result.passed, result.evidence


def test_self_penetration_passes_for_well_separated_bodies():
    from knockout.eval.checks.clip_kinematics import self_penetration_within_bound

    # 3 bodies, 2 frames. Body 0 and 2 are non-adjacent and far apart (1m);
    # body 0-1 is a parent-child pair placed intentionally close (must be
    # excluded, not flagged).
    rigid_body_pos = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [1.0, 0.0, 0.0]],
        ]
    )
    body_names = ["Root", "Child", "Far"]
    parent_indices = [-1, 0, -1]
    body_radii = {"Root": 0.08, "Child": 0.05, "Far": 0.08}

    result = self_penetration_within_bound(
        rigid_body_pos, body_names, parent_indices, body_radii, mjcf_exclude_pairs=set()
    )

    assert result.passed, result.evidence


def test_self_penetration_flags_overlapping_non_adjacent_bodies():
    from knockout.eval.checks.clip_kinematics import self_penetration_within_bound

    # Body 0 ("Root") and body 2 ("Far") are NOT parent-child and NOT in the
    # exclude set, but their centers are 0.05m apart while their radii sum to
    # 0.16m (0.08 + 0.08) -- a clear penetration.
    rigid_body_pos = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.05, 0.0, 0.0]],
        ]
    )
    body_names = ["Root", "Child", "Far"]
    parent_indices = [-1, 0, -1]
    body_radii = {"Root": 0.08, "Child": 0.05, "Far": 0.08}

    result = self_penetration_within_bound(
        rigid_body_pos, body_names, parent_indices, body_radii, mjcf_exclude_pairs=set()
    )

    assert not result.passed
    assert ("Root", "Far") in result.evidence["offending_pairs"] or (
        "Far",
        "Root",
    ) in result.evidence["offending_pairs"]


def test_self_penetration_respects_mjcf_exclude_pairs():
    from knockout.eval.checks.clip_kinematics import self_penetration_within_bound

    # Same Root-Far overlap as above, but ("Root", "Far") is declared excluded --
    # must not be flagged. Child is placed far away so only Root-Far overlaps.
    rigid_body_pos = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.05, 0.0, 0.0]],
        ]
    )
    body_names = ["Root", "Child", "Far"]
    parent_indices = [-1, 0, -1]
    body_radii = {"Root": 0.08, "Child": 0.05, "Far": 0.08}

    result = self_penetration_within_bound(
        rigid_body_pos,
        body_names,
        parent_indices,
        body_radii,
        mjcf_exclude_pairs={frozenset(("Root", "Far"))},
    )

    assert result.passed
