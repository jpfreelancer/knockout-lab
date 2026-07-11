"""soma23-specific MotionLib corrections shared by eval harness, tools, and
(eventually) training env construction.

Training env construction must call apply_soma23_left_x_sign_correction (or fix
the converter) before mimic reward reads get_motion_state — see
docs/superpowers/specs/2026-07-10-soma23-left-side-dof-sign-bug-findings.md."""
from __future__ import annotations

import torch

from protomotions.components.motion_lib import MotionLib

_SOMA23_LEFT_X_DOF_NAMES: tuple[str, ...] = (
    "LeftShoulder_x",
    "LeftArm_x",
    "LeftForeArm_x",
    "LeftHand_x",
    "LeftLeg_x",
    "LeftShin_x",
    "LeftFoot_x",
    "LeftToeBase_x",
)


def apply_soma23_left_x_sign_correction(motion_lib: MotionLib, dof_names: list[str]) -> None:
    """Negate the 8 left-side _x DOFs on every get_motion_state* output.

    convert_soma23_bvh_to_proto.py subselects source body rotations into MJCF
    body order with no per-body sagittal reflection, so left-side _x angles
    arrive with the wrong sign for the mirrored MJCF convention. Patched at
    the instance level (not the class) because this is a soma23 data quirk,
    not a MotionLib defect. Idempotent via an instance-level sentinel."""
    if getattr(motion_lib, "_soma23_left_x_corrected", False):
        return

    idx = torch.tensor(
        [dof_names.index(name) for name in _SOMA23_LEFT_X_DOF_NAMES],
        dtype=torch.long,
    )

    orig_state = motion_lib.get_motion_state
    orig_exact = motion_lib.get_motion_state_exact_frame

    def _corrected_state(motion_ids, motion_times, *args, **kwargs):
        st = orig_state(motion_ids, motion_times, *args, **kwargs)
        st.dof_pos[:, idx.to(st.dof_pos.device)] *= -1
        st.dof_vel[:, idx.to(st.dof_vel.device)] *= -1
        return st

    def _corrected_exact(motion_ids, frame_ids, *args, **kwargs):
        st = orig_exact(motion_ids, frame_ids, *args, **kwargs)
        st.dof_pos[:, idx.to(st.dof_pos.device)] *= -1
        st.dof_vel[:, idx.to(st.dof_vel.device)] *= -1
        return st

    motion_lib.get_motion_state = _corrected_state
    motion_lib.get_motion_state_exact_frame = _corrected_exact
    motion_lib._soma23_left_x_corrected = True
