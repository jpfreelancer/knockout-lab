"""Genesis zero-action tip calibration for margin root-kick amplitudes.

Does NOT train. Spawns soma23, resets to the clip reference pose, applies
reference-centered pitch/roll kicks (body-axis +/-delta about the reference,
same as margin_eval), and steps with zero action.

Usage:
  source .venv_wsl/bin/activate
  export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
  python -m tools.eval.calibrate_root_kick --amplitudes-deg 5,10,15 --max-steps 120
"""
from __future__ import annotations

import argparse

import torch
from protomotions.simulator.base_simulator.simulator_state import ResetState, StateConversion
from protomotions.utils.rotations import quat_rotate_inverse

from knockout.eval.harness import GenesisEvalSession
from knockout.eval.margin_eval import compose_reference_root_kick

STAND_MOTION_FILE = "runs/stand_probe/idle_loop_v1/stand_motion.pt"


def _horizontal_pg(root_rot_xyzw: torch.Tensor) -> float:
    g = torch.tensor([[0.0, 0.0, -1.0]], device=root_rot_xyzw.device, dtype=root_rot_xyzw.dtype)
    pg = quat_rotate_inverse(root_rot_xyzw, g, w_last=True)
    return float(pg[0, :2].norm().item())


def _geodesic_deg(q1: torch.Tensor, q2: torch.Tensor) -> float:
    dot = (q1 * q2).sum(-1).abs().clamp(max=1.0)
    return float(torch.rad2deg(2.0 * torch.acos(dot))[0].item())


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
        zero_action = torch.zeros(1, env.robot_config.number_of_actions, device=device)

        env.reset()
        ref_root = env.simulator.get_root_state(env_ids)
        ref_dof = env.simulator.get_dof_state(env_ids)
        ref_root_pos = ref_root.root_pos.clone()
        ref_root_rot = ref_root.root_rot.clone()
        ref_dof_pos = ref_dof.dof_pos.clone()
        num_dofs = ref_dof_pos.shape[-1]
        default_height = float(env.robot_config.default_root_height)
        pg_ref = _horizontal_pg(ref_root_rot)
        print(f"reference pg_horizontal={pg_ref:.4f}")

        for axis in ("pitch", "roll"):
            for amp in amps:
                kicked = compose_reference_root_kick(ref_root_rot, axis, amp)
                reset_state = ResetState(
                    root_pos=ref_root_pos,
                    root_rot=kicked,
                    root_vel=torch.zeros(1, 3, device=device),
                    root_ang_vel=torch.zeros(1, 3, device=device),
                    dof_pos=ref_dof_pos,
                    dof_vel=torch.zeros(1, num_dofs, device=device),
                    state_conversion=StateConversion.COMMON,
                )
                env.simulator.reset_envs(reset_state, None, env_ids)
                geo = _geodesic_deg(
                    env.simulator.get_root_state(env_ids).root_rot, ref_root_rot
                )
                pg0 = _horizontal_pg(env.simulator.get_root_state(env_ids).root_rot)
                tip_step = None
                for t in range(args.max_steps):
                    env.simulator.step(zero_action)
                    pg = _horizontal_pg(env.simulator.get_root_state(env_ids).root_rot)
                    height = float(env.simulator.get_root_state(env_ids).root_pos[0, 2].item())
                    if tip_step is None and (pg > 0.7 or height < default_height * 0.5):
                        tip_step = t
                        break
                print(
                    f"axis={axis} amp_deg={amp} geodesic_deg={geo:.2f} pg0={pg0:.4f} "
                    f"tip_step={tip_step} "
                    f"ok_visible={abs(geo - amp) < 0.5} "
                    f"ok_not_instant={tip_step is None or tip_step >= 2}"
                )
    finally:
        session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
