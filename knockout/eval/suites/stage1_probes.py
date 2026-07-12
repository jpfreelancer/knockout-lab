"""Stage-1 Genesis probe suite (rung 3). Thresholds from gate profile only."""
from __future__ import annotations

from pathlib import Path

import torch

from knockout.eval.checks.stage1_probes import (
    contact_noise_below_floor,
    finite_states_under_bounded_random,
    foot_geometry_plausible,
    joint_positions_within_clamp,
    torque_below_saturation,
    zero_action_lean_within_bound,
)
from knockout.eval.gate_profiles import GateProfile
from knockout.eval.harness import GenesisEvalSession
from knockout.eval.result import RUNS_EVAL_ROOT, SuiteResult, write_run
from protomotions.utils.rotations import quat_rotate_inverse

_ZERO_ACTION_STEPS = 250
_FOOT_BODIES = ("LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase")


def _effort_limits_tensor(session: GenesisEvalSession, device: str) -> torch.Tensor:
    limits = [
        session.env.robot_config.control.control_info[name].effort_limit
        for name in session.kinematic_info.dof_names
    ]
    return torch.tensor(limits, device=device).unsqueeze(0)


def run_stage1_probes(
    device: str = "cuda", gate_profile: GateProfile | None = None, run_root: Path | None = None,
) -> SuiteResult:
    from knockout.eval.gate_profiles import STAND_READINESS_V1

    profile = gate_profile or STAND_READINESS_V1
    result = SuiteResult(suite_name="stage1_probes")
    session = GenesisEvalSession(motion_file=None, device=device)
    session.setup()

    try:
        zero_action = torch.zeros(1, session.env.robot_config.number_of_actions, device=device)
        world_gravity = torch.tensor([[0.0, 0.0, -1.0]], device=device)
        gravity_frames = []
        for _ in range(_ZERO_ACTION_STEPS):
            session.env.simulator.step(zero_action)
            root_rot = session.env.simulator.get_root_state().root_rot
            gravity_frames.append(quat_rotate_inverse(root_rot, world_gravity, w_last=True)[0])
        result.add(zero_action_lean_within_bound(
            torch.stack(gravity_frames), profile.zero_action_lean_max_rad,
        ))

        state_samples = []
        for _ in range(50):
            action = torch.randn(1, session.env.robot_config.number_of_actions, device=device) * 0.5
            session.env.simulator.step(action)
            dof = session.env.simulator.get_dof_state().dof_pos
            body = session.env.simulator.get_bodies_state().rigid_body_pos
            state_samples.append(torch.cat([dof.flatten(), body.flatten()]))
        result.add(finite_states_under_bounded_random(torch.stack(state_samples)))

        dof_state = session.env.simulator.get_dof_state()
        ki = session.kinematic_info
        result.add(joint_positions_within_clamp(
            dof_state.dof_pos,
            ki.dof_limits_lower.to(device).unsqueeze(0),
            ki.dof_limits_upper.to(device).unsqueeze(0),
            profile.joint_clamp_tolerance_rad,
        ))

        torques = session.env.simulator.get_dof_forces().dof_forces
        result.add(torque_below_saturation(
            torques, _effort_limits_tensor(session, device), profile.torque_saturation_max_fraction,
        ))

        contacts = session.env.simulator.get_binary_body_contacts().rigid_body_contacts[0]
        planted = torch.zeros_like(contacts, dtype=torch.bool)
        foot_idx = [session.body_index[n] for n in _FOOT_BODIES if n in session.body_index]
        planted[foot_idx] = True
        result.add(contact_noise_below_floor(contacts.bool(), planted, profile.contact_noise_floor_max))

        body_state = session.env.simulator.get_bodies_state()
        foot_heights = body_state.rigid_body_pos[0, foot_idx, 2]
        result.add(foot_geometry_plausible(foot_heights))
    finally:
        session.close()

    write_run(result, root=run_root or RUNS_EVAL_ROOT)
    return result
