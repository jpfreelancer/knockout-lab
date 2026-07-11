"""Per-frame pose-validity checks. soma23's DOFs are uniformly +/-180deg (no
anatomical backstop from physics), so these matter more here than on a rig
with real joint limits."""
from __future__ import annotations

import torch

from knockout.eval.result import CheckResult


def root_xy_within_foot_stance_hull(
    rigid_body_pos: torch.Tensor,
    reference_contacts: torch.Tensor,
    foot_groups: list[list[int]],
    margin: float = 0.05,
) -> CheckResult:
    """On frames with >=2 planted DISTINCT FEET, the root's XY projection
    should fall within a margin around a circle centered on the planted-body
    centroid with radius = max distance from centroid to any planted body --
    a coarse stance-stability check, NOT a convex hull of sole geometry
    (KinematicInfo does not expose per-corner sole points; see
    docs/eval-gates-catalog.md). foot_groups is one list of body indices per
    physical foot (e.g. [[LeftFoot, LeftToeBase], [RightFoot, RightToeBase]])
    -- a foot counts as planted if ANY of its own bodies is in contact, so a
    single stance foot whose Foot AND ToeBase are both labeled planted is one
    planted foot, not two."""
    offending_frames: list[int] = []
    num_frames = rigid_body_pos.shape[0]

    for frame in range(num_frames):
        planted_groups = [
            group for group in foot_groups
            if any(reference_contacts[frame, i] > 0.5 for i in group)
        ]
        if len(planted_groups) < 2:
            continue

        planted_bodies = [i for group in planted_groups for i in group if reference_contacts[frame, i] > 0.5]
        hull_xy = rigid_body_pos[frame, planted_bodies, :2]
        root_xy = rigid_body_pos[frame, 0, :2]
        center = hull_xy.mean(dim=0)
        max_radius = (hull_xy - center).norm(dim=-1).max().item()
        distance_from_center = (root_xy - center).norm().item()

        if distance_from_center > max_radius + margin:
            offending_frames.append(frame)

    return CheckResult(
        name="root_xy_within_foot_stance_hull",
        passed=len(offending_frames) == 0,
        backend="none",
        evidence={"offending_frames": offending_frames[:10], "num_offending": len(offending_frames)},
        threshold={"margin_m": margin},
    )


PUSH_OFF_MAX_TILT_DEG = 30.0
"""Calibrated against the measured toe tilt at the last in-contact frame
before natural liftoff on two clean walk/jog clips from
soma23_bones_seed_mini.pt: motion 2 (28.1deg, RightToeBase, frame 41,
contact drops to 0 on the very next frame) and motion 4 (26.7deg,
RightToeBase, frame 66, same pattern) -- both a smooth, monotonic tilt
ramp while genuinely in contact, the signature of real push-off, not a
defect. Rounded up from the higher of the two measurements. The prior
20deg threshold (calibrated for quasi-static standing) flagged this
legitimate gait phase on every dynamic clip. Does not admit motion 1's
43.8-108.99deg outlier on the same body (an abrupt tilt-at-contact-onset,
not a gradual pre-liftoff ramp, on a clip independently flagged by
self_penetration_within_bound for crossed limbs) -- see
docs/superpowers/specs/2026-07-10-clip-admission-gate-results.md Phase 4."""


def foot_up_axis_near_vertical(
    rigid_body_rot: torch.Tensor,
    reference_contacts: torch.Tensor,
    foot_body_indices: list[int],
    max_tilt_deg: float = PUSH_OFF_MAX_TILT_DEG,
) -> CheckResult:
    """On planted frames, each foot's local up-axis (rotated into world frame)
    must stay near vertical -- a sole-flatness proxy. Full per-corner ground-
    contact geometry would need MJCF geom extraction beyond KinematicInfo;
    this checks orientation only."""
    from protomotions.utils.rotations import quat_rotate

    max_tilt = 0.0
    offending: list[int] = []
    world_up = torch.tensor([0.0, 0.0, 1.0])

    for body_idx in foot_body_indices:
        quats = rigid_body_rot[:, body_idx, :]
        rotated_up = quat_rotate(quats, world_up.expand(quats.shape[0], 3), w_last=True)
        cos_tilt = rotated_up[:, 2].clamp(-1.0, 1.0)
        tilt_deg = torch.rad2deg(torch.acos(cos_tilt))

        in_contact = reference_contacts[:, body_idx] > 0.5
        if in_contact.any():
            worst = tilt_deg[in_contact].max().item()
            max_tilt = max(max_tilt, worst)
            if worst > max_tilt_deg:
                offending.append(body_idx)

    return CheckResult(
        name="foot_up_axis_near_vertical",
        passed=len(offending) == 0,
        backend="none",
        evidence={"max_tilt_deg": max_tilt, "offending_body_indices": offending},
        threshold={"max_tilt_deg": max_tilt_deg},
    )


def joint_angles_within_generic_ceiling(
    dof_pos: torch.Tensor, dof_names: list[str], ceiling_rad: float
) -> CheckResult:
    """soma23 has no anatomical backstop from physics -- this coarse,
    axis-agnostic ceiling is a knockout-owned constraint added on top, since
    physics won't stop an impossible generated-clip frame. Expects the
    commanded clip reference (MotionLib get_motion_state* dof_pos), not a
    Genesis readback -- Genesis PD may clamp impossible commanded angles."""
    abs_angles = dof_pos.abs()
    violating_any_frame = (abs_angles > ceiling_rad).any(dim=0)
    offending_dofs = [dof_names[i] for i in violating_any_frame.nonzero(as_tuple=True)[0].tolist()]

    return CheckResult(
        name="joint_angles_within_generic_ceiling",
        passed=len(offending_dofs) == 0,
        backend="none",
        evidence={"offending_dofs": offending_dofs, "max_abs_angle_rad": abs_angles.max().item()},
        threshold={"ceiling_rad": ceiling_rad},
    )
