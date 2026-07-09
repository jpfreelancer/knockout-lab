"""Pure geometric checks over a replayed clip's kinematic trajectory. No
simulator dependency, so these are unit-testable with synthetic fixtures and
reused unchanged under any future physics-stepped probe."""
from __future__ import annotations

import torch

from knockout.eval.result import CheckResult


def finite_motion_data(
    rigid_body_pos: torch.Tensor, rigid_body_rot: torch.Tensor, dof_pos: torch.Tensor
) -> CheckResult:
    """No NaN/Inf in any packaged motion field. MotionLib.get_motion_state_exact_frame
    builds RobotState via from_dict, which sets tensors via setattr AFTER
    __post_init__ runs -- bypassing RobotState's own finiteness assertion. A
    NaN-poisoned .pt clip would otherwise load silently."""
    pos_finite = bool(torch.isfinite(rigid_body_pos).all())
    rot_finite = bool(torch.isfinite(rigid_body_rot).all())
    dof_finite = bool(torch.isfinite(dof_pos).all())

    return CheckResult(
        name="finite_motion_data",
        passed=pos_finite and rot_finite and dof_finite,
        backend="none",
        evidence={
            "rigid_body_pos_finite": pos_finite,
            "rigid_body_rot_finite": rot_finite,
            "dof_pos_finite": dof_finite,
        },
        threshold={},
    )


def bone_length_invariant(
    rigid_body_pos: torch.Tensor, parent_indices: list[int], tol: float = 0.02
) -> CheckResult:
    """Parent->child bone length must stay constant across frames (meters).
    A stretching bone signals a subselection/conversion bug (index mismatch,
    or a dropped/duplicated body)."""
    max_deviation = 0.0
    offending: list[int] = []

    for child_idx, parent_idx in enumerate(parent_indices):
        if parent_idx == -1:
            continue
        bone_lengths = (
            rigid_body_pos[:, child_idx, :] - rigid_body_pos[:, parent_idx, :]
        ).norm(dim=-1)
        deviation = (bone_lengths - bone_lengths[0]).abs().max().item()
        max_deviation = max(max_deviation, deviation)
        if deviation > tol:
            offending.append(child_idx)

    return CheckResult(
        name="bone_length_invariant",
        passed=len(offending) == 0,
        backend="none",
        evidence={"max_deviation_m": max_deviation, "offending_body_indices": offending},
        threshold={"tol_m": tol},
    )


def foot_slide_within_bound(
    rigid_body_pos: torch.Tensor,
    reference_contacts: torch.Tensor,
    foot_body_indices: list[int],
    tol: float = 0.03,
) -> CheckResult:
    """Horizontal foot displacement while that foot is labeled in reference
    contact must stay within tol (m/frame). Kinematic replay bypasses physics
    (sim contact forces are ~0), so this uses the clip's own reference contact
    labels instead of sim-measured contact."""
    max_slide = 0.0
    offending: list[int] = []

    for body_idx in foot_body_indices:
        in_contact = reference_contacts[:, body_idx] > 0.5
        positions_xy = rigid_body_pos[:, body_idx, :2]
        frame_to_frame = (positions_xy[1:] - positions_xy[:-1]).norm(dim=-1)
        contact_both_frames = in_contact[1:] & in_contact[:-1]

        if contact_both_frames.any():
            slide = frame_to_frame[contact_both_frames].max().item()
            max_slide = max(max_slide, slide)
            if slide > tol:
                offending.append(body_idx)

    return CheckResult(
        name="foot_slide_within_bound",
        passed=len(offending) == 0,
        backend="none",
        evidence={"max_slide_m_per_frame": max_slide, "offending_body_indices": offending},
        threshold={"tol_m_per_frame": tol},
    )


def load_fidelity_to_reference(
    replayed_dof_pos: torch.Tensor, reference_dof_pos: torch.Tensor, tol: float = 1e-2
) -> CheckResult:
    """Genesis's replayed dof_pos must match the commanded MotionLib reference
    within tolerance (radians) -- confirms Genesis represented the clip
    faithfully, not just that it loaded without error."""
    error = (replayed_dof_pos - reference_dof_pos).abs()
    max_error = error.max().item()

    return CheckResult(
        name="load_fidelity_to_reference",
        passed=max_error < tol,
        backend="genesis",
        evidence={"max_error_rad": max_error, "mean_error_rad": error.mean().item()},
        threshold={"tol_rad": tol},
    )


def self_penetration_within_bound(
    rigid_body_pos: torch.Tensor,
    body_names: list[str],
    parent_indices: list[int],
    body_radii: dict[str, float],
    mjcf_exclude_pairs: set[frozenset[str]],
    margin_factor: float = 0.8,
) -> CheckResult:
    """Flags any non-adjacent body pair whose centers come closer than
    margin_factor * (radius_i + radius_j) in any frame. Parent-child pairs,
    sibling pairs under the same parent (branching joints where coarse
    bounding spheres overlap even when capsule geoms do not), and the MJCF's
    own explicit <contact><exclude> pairs are never flagged -- those overlaps
    are expected at the rest pose, not a conversion/retargeting defect. margin_factor < 1.0 accounts for this
    check's coarse bounding-sphere approximation of true capsule/box
    geometry (a conservative overestimate of penetration depth, not an exact
    mesh test) -- see body_geometry.py."""
    num_bodies = len(body_names)
    excluded: set[frozenset[str]] = set(mjcf_exclude_pairs)
    for child_idx, parent_idx in enumerate(parent_indices):
        if parent_idx != -1:
            excluded.add(frozenset((body_names[child_idx], body_names[parent_idx])))

    children_by_parent: dict[int, list[str]] = {}
    for child_idx, parent_idx in enumerate(parent_indices):
        if parent_idx != -1:
            children_by_parent.setdefault(parent_idx, []).append(body_names[child_idx])
    for siblings in children_by_parent.values():
        for i in range(len(siblings)):
            for j in range(i + 1, len(siblings)):
                excluded.add(frozenset((siblings[i], siblings[j])))

    min_clearance = float("inf")
    offending_pairs: list[tuple[str, str]] = []

    for i in range(num_bodies):
        for j in range(i + 1, num_bodies):
            name_i, name_j = body_names[i], body_names[j]
            if frozenset((name_i, name_j)) in excluded:
                continue
            if name_i not in body_radii or name_j not in body_radii:
                continue

            distance = (rigid_body_pos[:, i, :] - rigid_body_pos[:, j, :]).norm(dim=-1)
            bound = margin_factor * (body_radii[name_i] + body_radii[name_j])
            clearance = (distance - bound).min().item()
            min_clearance = min(min_clearance, clearance)

            if clearance < 0.0:
                offending_pairs.append((name_i, name_j))

    return CheckResult(
        name="self_penetration_within_bound",
        passed=len(offending_pairs) == 0,
        backend="none",
        evidence={"offending_pairs": offending_pairs, "min_clearance_m": min_clearance},
        threshold={"margin_factor": margin_factor},
    )
