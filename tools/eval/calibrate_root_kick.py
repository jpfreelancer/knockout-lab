"""Genesis zero-action tip calibration for margin root-kick amplitudes.

Does NOT train. Spawns soma23 at default pose, applies a root pitch/roll kick
via COMMON ResetState (xyzw), steps with zero action, logs projected-gravity
horizontal norm and tip/terminate proxy.

Usage:
  source .venv_wsl/bin/activate
  export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
  python -m tools.eval.calibrate_root_kick --amplitudes-deg 5,10,15 --max-steps 120
"""
from __future__ import annotations

import argparse
import math

import torch
from protomotions.simulator.base_simulator.simulator_state import ResetState, StateConversion
from protomotions.utils.rotations import quat_from_angle_axis, quat_mul, quat_rotate_inverse

from knockout.eval.harness import GenesisEvalSession

STAND_MOTION_FILE = "runs/stand_probe/idle_loop_v1/stand_motion.pt"


def _kick_quat(axis: str, amplitude_deg: float, device: torch.device) -> torch.Tensor:
    angle = torch.tensor([math.radians(amplitude_deg)], device=device)
    if axis == "pitch":
        ax = torch.tensor([[0.0, 1.0, 0.0]], device=device)
    elif axis == "roll":
        ax = torch.tensor([[1.0, 0.0, 0.0]], device=device)
    else:
        raise ValueError(f"axis must be pitch|roll, got {axis!r}")
    return quat_from_angle_axis(angle, ax, w_last=True)


def _horizontal_pg(root_rot_xyzw: torch.Tensor) -> float:
    g = torch.tensor([[0.0, 0.0, -1.0]], device=root_rot_xyzw.device, dtype=root_rot_xyzw.dtype)
    pg = quat_rotate_inverse(root_rot_xyzw, g, w_last=True)
    return float(pg[0, :2].norm().item())


def _default_reset_state(
    session: GenesisEvalSession, dof_pos: torch.Tensor, root_rot: torch.Tensor
) -> ResetState:
    device = session.device
    num_dofs = session.kinematic_info.num_dofs
    root_pos = torch.tensor(
        [[0.0, 0.0, session.env.robot_config.default_root_height]], device=device
    )
    return ResetState(
        root_pos=root_pos,
        root_rot=root_rot,
        root_vel=torch.zeros(1, 3, device=device),
        root_ang_vel=torch.zeros(1, 3, device=device),
        dof_pos=dof_pos,
        dof_vel=torch.zeros(1, num_dofs, device=device),
        state_conversion=StateConversion.COMMON,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--amplitudes-deg", default="5,10,15")
    parser.add_argument("--max-steps", type=int, default=120)
    args = parser.parse_args()
    amps = [float(x) for x in args.amplitudes_deg.split(",")]

    session = GenesisEvalSession(
        motion_file=STAND_MOTION_FILE, device="cuda", motion_id=0
    )
    session.setup()
    try:
        env = session.env
        device = session.device
        env_ids = torch.tensor([0], device=device, dtype=torch.long)
        default_dof = env.robot_config.default_dof_pos.unsqueeze(0).to(device)
        zero_action = torch.zeros(1, env.robot_config.number_of_actions, device=device)
        default_height = float(env.robot_config.default_root_height)

        for axis in ("pitch", "roll"):
            for amp in amps:
                identity = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device)
                kicked = quat_mul(_kick_quat(axis, amp, device), identity, w_last=True)
                reset_state = _default_reset_state(session, default_dof, kicked)
                env.simulator.reset_envs(reset_state, None, env_ids)
                pg0 = _horizontal_pg(env.simulator.get_root_state().root_rot)
                tip_step = None
                for t in range(args.max_steps):
                    env.simulator.step(zero_action)
                    pg = _horizontal_pg(env.simulator.get_root_state().root_rot)
                    height = float(env.simulator.get_root_state().root_pos[0, 2].item())
                    if tip_step is None and (pg > 0.7 or height < default_height * 0.5):
                        tip_step = t
                        break
                print(
                    f"axis={axis} amp_deg={amp} pg0={pg0:.4f} tip_step={tip_step} "
                    f"ok_visible={pg0 >= 0.05} ok_not_instant={tip_step is None or tip_step >= 2}"
                )
    finally:
        session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
