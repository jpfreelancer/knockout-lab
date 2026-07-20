"""Pure geometric checks over a replayed clip's kinematic trajectory. No
simulator dependency, so these are unit-testable with synthetic fixtures and
reused unchanged under any future physics-stepped probe."""
from __future__ import annotations

import torch

from knockout.eval.result import CheckResult


MAX_PLAUSIBLE_PLANTED_DISPLACEMENT_M_PER_FRAME = 0.5
"""A planted-foot label this implausible is a swing-foot mislabel, not a
real slide: ~17x foot_slide_within_bound's own 0.03 m/frame violation
tolerance (so this never masks a genuine slide violation) and ~11x
smaller than the 5.7 m/frame swing-foot artifact actually observed on the
shipped BONES-SEED mini clip (171 m/s -- physically impossible for a foot
in contact). Assumes the BONES-SEED converter's fixed 30fps
motion_for_trackers output convention (deep-dive-bones-seed.md Sec 3)."""


def robust_planted_mask(
    rigid_body_pos: torch.Tensor,
    reference_contacts: torch.Tensor,
    foot_body_indices: list[int],
    max_displacement_m_per_frame: float = MAX_PLAUSIBLE_PLANTED_DISPLACEMENT_M_PER_FRAME,
) -> torch.Tensor:
    """Cross-validates the converter's raw ground-contact label against
    kinematic evidence before any downstream check trusts a frame as
    "planted": a frame keeps its raw label only if the body's own
    frame-to-frame speed is ALSO physically plausible for a planted foot.
    One shared home for foot_slide_within_bound, root_xy_within_foot_stance_hull,
    and foot_up_axis_near_vertical -- training-pipeline-design.md Sec 5.1's
    finding was that a single mislabeled swing foot cascades into all
    three as one bug, not three."""
    robust = reference_contacts.clone() > 0.5
    for body_idx in foot_body_indices:
        positions_xy = rigid_body_pos[:, body_idx, :2]
        frame_to_frame = (positions_xy[1:] - positions_xy[:-1]).norm(dim=-1)
        implausible = frame_to_frame > max_displacement_m_per_frame
        # Either endpoint of an over-fast transition could be the mislabel;
        # drop both rather than guess which one is correct.
        robust[1:, body_idx] &= ~implausible
        robust[:-1, body_idx] &= ~implausible
    return robust.float()


def finite_motion_data(
    rigid_body_pos: torch.Tensor,
    rigid_body_rot: torch.Tensor,
    dof_pos: torch.Tensor,
    local_rigid_body_rot: torch.Tensor | None = None,
    decoded_dof_pos: torch.Tensor | None = None,
) -> CheckResult:
    """No NaN/Inf in any packaged or consumed motion field. MotionLib.get_motion_state_exact_frame
    builds RobotState via from_dict, which sets tensors via setattr AFTER
    __post_init__ runs -- bypassing RobotState's own finiteness assertion. A
    NaN-poisoned .pt clip would otherwise load silently."""
    pos_finite = bool(torch.isfinite(rigid_body_pos).all())
    rot_finite = bool(torch.isfinite(rigid_body_rot).all())
    dof_finite = bool(torch.isfinite(dof_pos).all())
    lrs_finite = local_rigid_body_rot is None or bool(torch.isfinite(local_rigid_body_rot).all())
    decoded_finite = decoded_dof_pos is None or bool(torch.isfinite(decoded_dof_pos).all())

    return CheckResult(
        name="finite_motion_data",
        passed=pos_finite and rot_finite and dof_finite and lrs_finite and decoded_finite,
        backend="none",
        evidence={
            "rigid_body_pos_finite": pos_finite,
            "rigid_body_rot_finite": rot_finite,
            "dof_pos_finite": dof_finite,
            "lrs_finite": lrs_finite,
            "decoded_dof_pos_finite": decoded_finite,
        },
        threshold={},
    )


def reference_contacts_present(reference_contacts: torch.Tensor | None) -> CheckResult:
    """MotionLib discards all-zero contact tensors; admission must fail closed."""
    present = reference_contacts is not None
    return CheckResult(
        name="reference_contacts_present",
        passed=present,
        backend="none",
        evidence={
            "reason": None if present else "MotionLib contacts missing or discarded (all-zero)"
        },
        threshold={},
    )


def _foot_group_contact(reference_contacts: torch.Tensor, indices: list[int]) -> torch.Tensor:
    """[T] bool — True if any body in the group is labeled in contact."""
    if not indices:
        return torch.zeros(reference_contacts.shape[0], dtype=torch.bool)
    return (reference_contacts[:, indices] > 0.5).any(dim=-1)


def reference_contacts_nonempty_stance(
    reference_contacts: torch.Tensor | None,
    left_foot_indices: list[int],
    right_foot_indices: list[int],
) -> CheckResult:
    """At least one frame has a planted left or right foot group."""
    if reference_contacts is None:
        return CheckResult(
            name="reference_contacts_nonempty_stance",
            passed=False,
            backend="none",
            evidence={"reason": "reference_contacts is None"},
            threshold={},
        )
    left = _foot_group_contact(reference_contacts, left_foot_indices)
    right = _foot_group_contact(reference_contacts, right_foot_indices)
    any_planted = bool((left | right).any())
    return CheckResult(
        name="reference_contacts_nonempty_stance",
        passed=any_planted,
        backend="none",
        evidence={
            "frames_with_left": int(left.sum().item()),
            "frames_with_right": int(right.sum().item()),
            "num_frames": int(reference_contacts.shape[0]),
        },
        threshold={},
    )


def reference_contacts_feet_alternate(
    reference_contacts: torch.Tensor | None,
    left_foot_indices: list[int],
    right_foot_indices: list[int],
    *,
    min_switches: int = 2,
) -> CheckResult:
    """Count exclusive-stance switches (L-only ↔ R-only). Double-support-only fails."""
    if reference_contacts is None:
        return CheckResult(
            name="reference_contacts_feet_alternate",
            passed=False,
            backend="none",
            evidence={"reason": "reference_contacts is None"},
            threshold={"min_switches": min_switches},
        )
    left = _foot_group_contact(reference_contacts, left_foot_indices)
    right = _foot_group_contact(reference_contacts, right_foot_indices)
    exclusive = torch.where(
        left & ~right,
        torch.tensor(1, device=reference_contacts.device),
        torch.where(
            right & ~left,
            torch.tensor(2, device=reference_contacts.device),
            torch.tensor(0, device=reference_contacts.device),
        ),
    )
    labeled = exclusive[exclusive > 0]
    switches = 0
    if labeled.numel() >= 2:
        switches = int((labeled[1:] != labeled[:-1]).sum().item())
    return CheckResult(
        name="reference_contacts_feet_alternate",
        passed=switches >= min_switches,
        backend="none",
        evidence={
            "stance_switches": switches,
            "exclusive_left_frames": int((exclusive == 1).sum().item()),
            "exclusive_right_frames": int((exclusive == 2).sum().item()),
        },
        threshold={"min_switches": min_switches},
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
    replayed_dof_pos: torch.Tensor,
    reference_dof_pos: torch.Tensor,
    hinge_axes_map: dict[int, torch.Tensor],
    tol: float = 1e-2,
) -> CheckResult:
    """Compares Genesis's replayed dof_pos against the commanded MotionLib
    reference in ORIENTATION space (per-ball-joint geodesic angle), not as
    a raw per-DOF-angle difference. soma23 approximates every ball joint
    with 3 orthogonal hinges, and that 3-parameter decomposition is
    non-unique -- the verified alternate-solution identity
    (roll+pi, pi-pitch, yaw+pi) [see pose_lib.py's own
    extract_qpos_from_transforms 'euler_xyz' branch and its documented
    Rx@Ry@Rz composition order] produces the IDENTICAL orientation from a
    hinge triple that looks nothing alike element-wise. A raw per-angle
    comparison flags that as a large error for an identical pose;
    comparing the compounded orientation -- via the same pristine
    ProtoMotions FK helper that builds it during training/replay, never
    re-derived here -- does not."""
    from protomotions.components.pose_lib import (
        extract_transforms_from_qpos_non_root_ignore_fixed_helper as compound_hinge_rotations,
    )
    from protomotions.utils.rotations import matrix_to_quaternion

    replayed_mats = compound_hinge_rotations(hinge_axes_map, replayed_dof_pos)
    reference_mats = compound_hinge_rotations(hinge_axes_map, reference_dof_pos)
    replayed_quat = matrix_to_quaternion(replayed_mats, w_last=True)
    reference_quat = matrix_to_quaternion(reference_mats, w_last=True)

    dot = (replayed_quat * reference_quat).sum(dim=-1).abs().clamp(-1.0, 1.0)
    geodesic_angle = 2.0 * torch.acos(dot)
    max_error = geodesic_angle.max().item()

    return CheckResult(
        name="load_fidelity_to_reference",
        passed=max_error < tol,
        backend="genesis",
        evidence={"max_error_rad": max_error, "mean_error_rad": geodesic_angle.mean().item()},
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
