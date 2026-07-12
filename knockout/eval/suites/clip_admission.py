"""Extensible clip-admission suite: replay + kinematics + poses + (topology).
Runs cheap -> expensive; a suite is a conjunction (any failed check fails
admission)."""
from __future__ import annotations

from enum import Enum
from pathlib import Path

import torch

from knockout.eval.anatomical_limits import GENERIC_HINGE_CEILING_RAD
from knockout.eval.body_geometry import body_bounding_radii, self_collision_exclusion_pairs
from knockout.eval.checks.clip_kinematics import (
    bone_length_invariant,
    finite_motion_data,
    foot_slide_within_bound,
    load_fidelity_to_reference,
    reference_contacts_present,
    robust_planted_mask,
    self_penetration_within_bound,
)
from knockout.eval.checks.clip_poses import (
    foot_up_axis_near_vertical,
    joint_angles_within_generic_ceiling,
    root_xy_within_foot_stance_hull,
)
from knockout.eval.checks.clip_topology import left_right_sides_not_swapped
from knockout.eval.harness import ClipReplay, GenesisEvalSession, mjcf_path_from_robot_config
from knockout.eval.result import RUNS_EVAL_ROOT, SuiteResult, write_run

FOOT_BODY_NAMES = ["LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"]
# Body-index groups per physical foot, for checks that must count planted
# FEET (root_xy_within_foot_stance_hull), as opposed to checks that
# legitimately evaluate each sub-body independently (foot_slide_within_bound,
# foot_up_axis_near_vertical). Order matches FOOT_BODY_NAMES pairing.
FOOT_GROUPS = [["LeftFoot", "LeftToeBase"], ["RightFoot", "RightToeBase"]]


class SourceTopology(Enum):
    SOMA_SUBSELECT = "soma_subselect"
    NON_SOMA_RETARGETED = "non_soma_retargeted"


def run_clip_admission(
    motion_file: str,
    source_topology: SourceTopology,
    skip_topology_checks: bool = False,
    device: str = "cuda",
    run_root: Path | None = None,
    motion_id: int = 0,
    gate_version: str | None = None,
) -> tuple[SuiteResult, ClipReplay | None]:
    """Returns the suite result alongside the Genesis-replayed ClipReplay (or
    None if a check failed before replay ran, e.g. finite_motion_data) --
    letting a caller (e.g. tools/eval/admit_clips.py's --render-dir) render
    the pose it just admitted without paying for a second Genesis pass.
    motion_id selects which motion to validate out of a possibly
    multi-motion library file (e.g. the shipped BONES-SEED mini corpus
    packs 61 motions into one .pt) -- defaults to 0 for the common
    single-motion-per-file case (one clip = one converter output)."""
    if skip_topology_checks and source_topology != SourceTopology.SOMA_SUBSELECT:
        raise ValueError(
            "skip_topology_checks is only permitted for a soma_subselect source "
            "already verified once through the real Genesis pipeline."
        )

    result = SuiteResult(suite_name="clip_admission")
    replay: ClipReplay | None = None
    from knockout.motion.provenance import read_provenance

    has_provenance = read_provenance(motion_file) is not None
    session = GenesisEvalSession(
        motion_file=motion_file,
        device=device,
        motion_id=motion_id,
        gate_version=gate_version,
        allow_legacy_runtime=not has_provenance,
        require_admission_passed=False,
    )
    session.setup()

    try:
        start = int(session.motion_lib.length_starts[motion_id].item())
        num_frames = int(session.motion_lib.motion_num_frames[motion_id].item())
        end = start + num_frames

        lrs_slice = None
        if session.motion_lib.lrs is not None:
            lrs_slice = session.motion_lib.lrs[start:end]

        motion_id_tensor = torch.tensor([motion_id], device=session.device)
        decoded_dof_frames = []
        for frame_id in range(num_frames):
            frame_state = session.motion_lib.get_motion_state_exact_frame(
                motion_id_tensor,
                torch.tensor([frame_id], dtype=torch.long, device=session.device),
            )
            decoded_dof_frames.append(frame_state.dof_pos[0])
        decoded_dof_pos = torch.stack(decoded_dof_frames)

        result.add(
            finite_motion_data(
                session.motion_lib.gts[start:end],
                session.motion_lib.grs[start:end],
                session.motion_lib.dps[start:end],
                local_rigid_body_rot=lrs_slice,
                decoded_dof_pos=decoded_dof_pos,
            )
        )
        if not result.passed:
            return result, replay

        kinematic_info = session.kinematic_info
        # bone_length_invariant reads the RAW clip (motion_lib.gts), not the
        # Genesis replay: KinematicReplayControl drives the sim from dof_pos
        # + root state only (ResetState never carries rigid_body_pos --
        # confirmed against its docstring and reset_envs), so Genesis
        # recomputes body positions via its own rigid-skeleton FK, which
        # enforces constant bone length by construction regardless of what
        # the raw clip says. A retargeting/subselection bug (index mismatch,
        # dropped/duplicated body) corrupts the raw clip's own gts, which is
        # exactly what this check exists to catch -- checking the
        # Genesis-replayed reconstruction instead would silently mask it.
        result.add(
            bone_length_invariant(session.motion_lib.gts[start:end], kinematic_info.parent_indices)
        )

        mjcf_path = mjcf_path_from_robot_config(session.env.robot_config)
        body_radii = body_bounding_radii(mjcf_path)
        mjcf_exclude_pairs = self_collision_exclusion_pairs(mjcf_path)

        replay = session.replay_motion(motion_id=motion_id)
        foot_body_indices = [kinematic_info.body_names.index(name) for name in FOOT_BODY_NAMES]
        foot_groups = [
            [kinematic_info.body_names.index(name) for name in group] for group in FOOT_GROUPS
        ]

        result.add(
            self_penetration_within_bound(
                replay.rigid_body_pos,
                kinematic_info.body_names,
                kinematic_info.parent_indices,
                body_radii,
                mjcf_exclude_pairs,
            )
        )

        result.add(
            load_fidelity_to_reference(
                replay.dof_pos, replay.reference_dof_pos, kinematic_info.hinge_axes_map
            )
        )

        if replay.reference_contacts is None:
            result.add(reference_contacts_present(None))
        else:
            robust_contacts = robust_planted_mask(
                replay.rigid_body_pos, replay.reference_contacts, foot_body_indices
            )
            result.add(foot_slide_within_bound(replay.rigid_body_pos, robust_contacts, foot_body_indices))
            result.add(
                root_xy_within_foot_stance_hull(replay.rigid_body_pos, robust_contacts, foot_groups)
            )
            result.add(
                foot_up_axis_near_vertical(replay.rigid_body_rot, robust_contacts, foot_body_indices)
            )

        result.add(
            joint_angles_within_generic_ceiling(
                replay.reference_dof_pos, kinematic_info.dof_names, GENERIC_HINGE_CEILING_RAD
            )
        )

        if source_topology == SourceTopology.NON_SOMA_RETARGETED or not skip_topology_checks:
            result.add(
                left_right_sides_not_swapped(
                    replay.rigid_body_pos,
                    replay.rigid_body_rot[:, 0, :],
                    kinematic_info.body_names,
                    kinematic_info.local_pos,
                    kinematic_info.parent_indices,
                )
            )
    finally:
        session.close()

    write_run(
        result,
        root=run_root or RUNS_EVAL_ROOT,
        extra={
            "motion_file": motion_file,
            "motion_id": motion_id,
            "source_topology": source_topology.value,
            "admits_kinematically": result.passed,
            "dynamic_trackability": "unverified",
        },
    )
    return result, replay
