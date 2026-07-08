import torch

from knockout.eval.checks.clip_kinematics import (
    bone_length_invariant,
    finite_motion_data,
    foot_slide_within_bound,
    load_fidelity_to_reference,
)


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


def test_finite_motion_data_fails_on_nan():
    pos = _straight_chain_positions(3)
    pos[1, 2, 0] = float("nan")
    rot = torch.zeros(3, 3, 4)
    rot[..., 3] = 1.0
    dof = torch.zeros(3, 2)

    assert not finite_motion_data(pos, rot, dof).passed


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


def test_load_fidelity_to_reference_passes_within_tolerance():
    replayed = torch.zeros(3, 2)
    reference = replayed + 1e-4

    assert load_fidelity_to_reference(replayed, reference, tol=1e-2).passed


def test_load_fidelity_to_reference_fails_outside_tolerance():
    replayed = torch.zeros(3, 2)
    reference = replayed.clone()
    reference[1, 0] = 0.5

    assert not load_fidelity_to_reference(replayed, reference, tol=1e-2).passed
