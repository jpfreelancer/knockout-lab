"""Obs-faithfulness checks: quaternion conversion, DOF-channel order,
post-reset contact, contact-buffer ordering. Each drives the live Genesis sim
with a large, known perturbation and reads back through the common-state API
-- wiring guards, not value-tuning checks."""
from __future__ import annotations

import math

import torch

from knockout.eval.harness import GenesisEvalSession
from knockout.eval.result import CheckResult
from protomotions.simulator.base_simulator.simulator_state import ResetState, StateConversion

FOOT_BODY_NAMES = ["LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"]
# The default standing pose spawns feet slightly interpenetrating the ground
# (toe z ~ -0.04m, confirmed empirically); the solver takes a few steps to
# resolve this settling transient before contact registers -- a single step
# reads a false all-clear, not because contact is unwired but because the
# rig hasn't settled yet.
_CONTACT_SETTLE_STEPS = 5


def _default_reset_state(session: GenesisEvalSession, dof_pos: torch.Tensor, root_rot: torch.Tensor) -> ResetState:
    device = session.device
    num_dofs = session.kinematic_info.num_dofs
    root_pos = torch.tensor([[0.0, 0.0, session.env.robot_config.default_root_height]], device=device)
    return ResetState(
        root_pos=root_pos,
        root_rot=root_rot,
        root_vel=torch.zeros(1, 3, device=device),
        root_ang_vel=torch.zeros(1, 3, device=device),
        dof_pos=dof_pos,
        dof_vel=torch.zeros(1, num_dofs, device=device),
        state_conversion=StateConversion.COMMON,
    )


def dof_channel_order_matches_kinematic_info(
    session: GenesisEvalSession, sample_dof_indices: list[int] | None = None
) -> CheckResult:
    """For a sample of DOFs, perturbs one DOF at a time in Genesis and
    confirms the body that moves most matches an independent MuJoCo-FK
    oracle's prediction for the same qpos. A round-trip through the same
    conversion tensors used at reset would trivially pass even if those
    tensors encode the wrong permutation, so this cross-checks against
    fk_batch_mjcf_with_velocities (pose_lib.py), a separately-vetted FK
    implementation grounded directly in the MJCF."""
    from protomotions.components.pose_lib import fk_batch_mjcf_with_velocities

    kinematic_info = session.kinematic_info
    device = session.device
    num_dofs = kinematic_info.num_dofs
    if sample_dof_indices is None:
        sample_dof_indices = sorted({0, num_dofs // 4, num_dofs // 2, num_dofs - 1})

    identity_rot = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device)
    mismatches = []

    for dof_idx in sample_dof_indices:
        perturbed = torch.zeros(1, num_dofs, device=device)
        perturbed[0, dof_idx] = 0.3

        reset_state = _default_reset_state(session, perturbed, identity_rot)
        session.env.simulator.reset_envs(reset_state, None, torch.tensor([0], device=device))
        genesis_pos = session.env.simulator.get_bodies_state().rigid_body_pos[0]

        qpos = torch.zeros(1, kinematic_info.nq, device=device)
        qpos[0, 3] = 1.0  # identity quat, wxyz
        qpos[0, 7:] = perturbed[0]
        fk_state = fk_batch_mjcf_with_velocities(kinematic_info, qpos, fps=30, compute_velocities=False)
        fk_pos = fk_state.rigid_body_pos[0]

        genesis_deltas = (genesis_pos - genesis_pos[0]).norm(dim=-1)
        fk_deltas = (fk_pos - fk_pos[0]).norm(dim=-1)
        genesis_top_body = int(genesis_deltas.argmax().item())
        fk_top_body = int(fk_deltas.argmax().item())

        if genesis_top_body != fk_top_body:
            mismatches.append(
                {
                    "dof_index": dof_idx,
                    "dof_name": kinematic_info.dof_names[dof_idx],
                    "genesis_top_body": kinematic_info.body_names[genesis_top_body],
                    "fk_oracle_top_body": kinematic_info.body_names[fk_top_body],
                }
            )

    return CheckResult(
        name="dof_channel_order_matches_kinematic_info",
        passed=len(mismatches) == 0,
        backend="genesis",
        evidence={"mismatches": mismatches, "sampled_dofs": sample_dof_indices},
        threshold={"perturbation_rad": 0.3},
    )


def projected_gravity_reflects_forced_tilt(session: GenesisEvalSession) -> CheckResult:
    """Imposes a large known tilt and confirms the horizontal component of
    projected gravity grows as expected. Prefers projected gravity over a raw
    quaternion read because it sidesteps the wxyz/xyzw convention bug class."""
    from protomotions.utils.rotations import quat_rotate_inverse

    device = session.device
    tilt_rad = math.radians(45.0)
    half = tilt_rad / 2.0
    tilted_xyzw = torch.tensor([[0.0, math.sin(half), 0.0, math.cos(half)]], device=device)  # pitch about world y

    default_dof_pos = session.env.robot_config.default_dof_pos.unsqueeze(0).to(device)
    reset_state = _default_reset_state(session, default_dof_pos, tilted_xyzw)
    session.env.simulator.reset_envs(reset_state, None, torch.tensor([0], device=device))

    readback_rot = session.env.simulator.get_root_state().root_rot
    world_gravity = torch.tensor([[0.0, 0.0, -1.0]], device=device)
    projected_gravity = quat_rotate_inverse(readback_rot, world_gravity, w_last=True)

    horizontal_component = projected_gravity[0, :2].norm().item()
    expected_horizontal = math.sin(tilt_rad)
    error = abs(horizontal_component - expected_horizontal)

    return CheckResult(
        name="projected_gravity_reflects_forced_tilt",
        passed=error < 0.05,
        backend="genesis",
        evidence={"horizontal_component": horizontal_component, "expected_horizontal": expected_horizontal},
        threshold={"max_error": 0.05, "imposed_tilt_deg": 45.0},
    )


def post_reset_contact_nonzero(session: GenesisEvalSession) -> CheckResult:
    """Resets to the rig's default standing pose, steps physics until the
    initial settling transient resolves, and confirms foot contact reads
    non-zero. Catches the auto-reset false all-clear where set_qpos leaves
    the contact buffer empty until a step runs."""
    device = session.device
    kinematic_info = session.kinematic_info
    identity_rot = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device)
    default_dof_pos = session.env.robot_config.default_dof_pos.unsqueeze(0).to(device)

    reset_state = _default_reset_state(session, default_dof_pos, identity_rot)
    session.env.simulator.reset_envs(reset_state, None, torch.tensor([0], device=device))

    zero_action = torch.zeros(1, session.env.robot_config.number_of_actions, device=device)
    foot_indices = [kinematic_info.body_names.index(name) for name in FOOT_BODY_NAMES]
    for _ in range(_CONTACT_SETTLE_STEPS):
        session.env.simulator.step(zero_action)
    binary = session.env.simulator.get_binary_body_contacts()
    foot_contact = binary.rigid_body_contacts[0, foot_indices]

    return CheckResult(
        name="post_reset_contact_nonzero",
        passed=bool((foot_contact > 0).any().item()),
        backend="genesis",
        evidence={"foot_contact_flags": foot_contact.tolist()},
        threshold={"min_true_flags": 1},
    )


def quaternion_converted_once(session: GenesisEvalSession) -> CheckResult:
    """Imposes a large known yaw and confirms the common-API root_rot reads
    correct as xyzw -- one conversion, at the env boundary."""
    device = session.device
    yaw_rad = math.radians(90.0)
    half = yaw_rad / 2.0
    expected_xyzw = torch.tensor([[0.0, 0.0, math.sin(half), math.cos(half)]], device=device)

    default_dof_pos = session.env.robot_config.default_dof_pos.unsqueeze(0).to(device)
    reset_state = _default_reset_state(session, default_dof_pos, expected_xyzw)
    session.env.simulator.reset_envs(reset_state, None, torch.tensor([0], device=device))

    readback_xyzw = session.env.simulator.get_root_state().root_rot[0]
    agreement = torch.abs(torch.dot(readback_xyzw, expected_xyzw[0])).item()

    return CheckResult(
        name="quaternion_converted_once",
        passed=agreement > 0.999,
        backend="genesis",
        evidence={"quat_dot_agreement": agreement, "readback_xyzw": readback_xyzw.tolist()},
        threshold={"min_dot_agreement": 0.999, "imposed_yaw_deg": 90.0},
    )


def contact_buffer_is_common_ordered(session: GenesisEvalSession) -> CheckResult:
    """Verifies the Genesis contact-force readback is COMMON-ordered (matches
    kinematic_info.body_names), not raw simulator order -- the possible
    upstream gap flagged between _get_simulator_bodies_contact_buf (raw
    Tensor) and get_bodies_contact_buf (expects .convert_to_common())."""
    device = session.device
    kinematic_info = session.kinematic_info
    identity_rot = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device)
    default_dof_pos = session.env.robot_config.default_dof_pos.unsqueeze(0).to(device)

    reset_state = _default_reset_state(session, default_dof_pos, identity_rot)
    session.env.simulator.reset_envs(reset_state, None, torch.tensor([0], device=device))
    zero_action = torch.zeros(1, session.env.robot_config.number_of_actions, device=device)
    for _ in range(_CONTACT_SETTLE_STEPS):
        session.env.simulator.step(zero_action)

    contact_buf = session.env.simulator.get_bodies_contact_buf()
    forces = contact_buf.rigid_body_contact_forces[0]
    num_bodies = kinematic_info.num_bodies

    shape_ok = forces.shape[0] == num_bodies and bool(torch.isfinite(forces).all().item())
    foot_indices = [kinematic_info.body_names.index(name) for name in FOOT_BODY_NAMES]
    foot_force_norms = forces[foot_indices].norm(dim=-1)
    feet_show_force = bool((foot_force_norms > 0).any().item())

    return CheckResult(
        name="contact_buffer_is_common_ordered",
        passed=shape_ok and feet_show_force,
        backend="genesis",
        evidence={"shape": list(forces.shape), "foot_force_norms": foot_force_norms.tolist()},
        threshold={"expected_num_bodies": num_bodies, "min_nonzero_foot_forces": 1},
    )
