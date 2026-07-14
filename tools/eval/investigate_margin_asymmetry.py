"""Investigate roll ± asymmetry in margin eval — frame/sign vs policy.

Does NOT train. Loads idle_loop_v2 checkpoint, measures:
  1) clean-reset root orientation (pg, approx euler)
  2) |pg| after world-left vs body-right ±roll kicks (symmetry check)
  3) foot contact XY / root XY / L-R stance asymmetry at reset
  4) short mean-action rollouts for mirrored roll pairs (same seed path)

Usage:
  source .venv_wsl/bin/activate
  export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
  python -m tools.eval.investigate_margin_asymmetry
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from protomotions.simulator.base_simulator.simulator_state import ResetState, StateConversion
from protomotions.utils.rotations import (
    quat_mul,
    quat_rotate,
    quat_rotate_inverse,
)

from knockout.protomotions_ext.genesis_runtime import apply_genesis_integration_shims

apply_genesis_integration_shims()

from knockout.eval.checkpoint_eval import load_inference_agent, record_mean_action_poses, shutdown_env
from knockout.eval.harness import mjcf_path_from_robot_config
from knockout.eval.margin_eval import (
    KickCondition,
    apply_root_orientation_kick,
    kick_quat_xyzw,
    projected_gravity_horizontal,
)
from knockout.eval.render import (
    load_mujoco_oracle,
    render_front_and_side,
    round_trip_matches_genesis_env,
)

CHECKPOINT = Path("runs/stand_short_probe_idle_loop_v2/last.ckpt")
OUT_DIR = Path("runs/eval/stand_short_probe_idle_loop_v2/margin/asymmetry_probe")
FOOT_BODIES = ("LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase")
ROLL_PAIRS_DEG = (5.0, 10.0, 15.0)
MAX_ROLLOUT_STEPS = 200


def _pg_vec(root_rot_xyzw: torch.Tensor) -> torch.Tensor:
    g = torch.tensor(
        [[0.0, 0.0, -1.0]], device=root_rot_xyzw.device, dtype=root_rot_xyzw.dtype
    )
    return quat_rotate_inverse(root_rot_xyzw, g, w_last=True)


def _approx_rpy_deg(root_rot_xyzw: torch.Tensor) -> dict[str, float]:
    """Body-frame projected gravity → approximate roll/pitch lean (deg)."""
    pg = _pg_vec(root_rot_xyzw)[0]
    # In body frame, gravity ≈ (sin_roll, -sin_pitch, -cos) for small angles
    # when yaw-free; use atan2 on horizontal components.
    roll = math.degrees(math.atan2(float(pg[0]), -float(pg[2])))
    pitch = math.degrees(math.atan2(-float(pg[1]), -float(pg[2])))
    return {
        "pg_x": float(pg[0]),
        "pg_y": float(pg[1]),
        "pg_z": float(pg[2]),
        "pg_horizontal": float(pg[:2].norm()),
        "approx_roll_deg": roll,
        "approx_pitch_deg": pitch,
    }


def _world_axis_unit(root_rot: torch.Tensor, local_axis: torch.Tensor) -> torch.Tensor:
    return quat_rotate(root_rot, local_axis, w_last=True)


def apply_kick_composition(
    env,
    env_ids: torch.Tensor,
    *,
    axis: str,
    amplitude_deg: float,
    composition: str,
) -> dict[str, float]:
    root = env.simulator.get_root_state(env_ids)
    dof = env.simulator.get_dof_state(env_ids)
    kick = kick_quat_xyzw(axis, amplitude_deg, device=env.device)
    if composition == "world_left":
        new_rot = quat_mul(kick.expand_as(root.root_rot), root.root_rot, w_last=True)
    elif composition == "body_right":
        new_rot = quat_mul(root.root_rot, kick.expand_as(root.root_rot), w_last=True)
    else:
        raise ValueError(composition)
    n = env_ids.numel()
    reset_state = ResetState(
        root_pos=root.root_pos,
        root_rot=new_rot,
        root_vel=torch.zeros(n, 3, device=env.device),
        root_ang_vel=torch.zeros(n, 3, device=env.device),
        dof_pos=dof.dof_pos,
        dof_vel=torch.zeros(n, dof.dof_pos.shape[-1], device=env.device),
        state_conversion=StateConversion.COMMON,
    )
    env.simulator.reset_envs(reset_state, None, env_ids)
    after = env.simulator.get_root_state(env_ids).root_rot
    return _approx_rpy_deg(after)


def stance_geometry(env) -> dict:
    bodies = env.simulator.get_bodies_state()
    names = list(env.robot_config.kinematic_info.body_names)
    idx = {n: i for i, n in enumerate(names)}
    root_xy = bodies.rigid_body_pos[0, 0, :2].detach().cpu()
    feet = {}
    for name in FOOT_BODIES:
        p = bodies.rigid_body_pos[0, idx[name]].detach().cpu()
        feet[name] = {
            "xyz": [float(x) for x in p],
            "xy_from_root": [float(p[0] - root_xy[0]), float(p[1] - root_xy[1])],
        }
    left_xy = torch.stack(
        [
            bodies.rigid_body_pos[0, idx["LeftFoot"], :2],
            bodies.rigid_body_pos[0, idx["LeftToeBase"], :2],
        ]
    ).mean(dim=0)
    right_xy = torch.stack(
        [
            bodies.rigid_body_pos[0, idx["RightFoot"], :2],
            bodies.rigid_body_pos[0, idx["RightToeBase"], :2],
        ]
    ).mean(dim=0)
    mid_xy = 0.5 * (left_xy + right_xy)
    # CoM proxy: mean of all body positions (not mass-weighted; diagnostic only)
    com_xy = bodies.rigid_body_pos[0, :, :2].mean(dim=0)
    lateral_sep = float((left_xy - right_xy).norm())
    # Positive y conventionally left in many humanoids — report raw signs
    root_to_mid = mid_xy - bodies.rigid_body_pos[0, 0, :2]
    com_to_mid = mid_xy - com_xy
    contacts = env.simulator.get_bodies_contact_buf().rigid_body_contact_forces[0]
    foot_forces = {
        name: float(contacts[idx[name]].norm().item()) for name in FOOT_BODIES
    }
    return {
        "root_xy": [float(x) for x in root_xy],
        "com_xy_unweighted": [float(x) for x in com_xy.detach().cpu()],
        "left_foot_mean_xy": [float(x) for x in left_xy.detach().cpu()],
        "right_foot_mean_xy": [float(x) for x in right_xy.detach().cpu()],
        "stance_midpoint_xy": [float(x) for x in mid_xy.detach().cpu()],
        "lateral_foot_separation_m": lateral_sep,
        "root_minus_mid_xy": [float(x) for x in root_to_mid.detach().cpu()],
        "com_minus_mid_xy": [float(x) for x in (-com_to_mid).detach().cpu()],
        "feet": feet,
        "foot_contact_force_norms": foot_forces,
        "left_minus_right_force": foot_forces["LeftFoot"]
        + foot_forces["LeftToeBase"]
        - foot_forces["RightFoot"]
        - foot_forces["RightToeBase"],
    }


def short_rollout_gt_proxy(agent, max_steps: int) -> dict[str, float]:
    """Mean-action steps after current env state (caller already reset+kicked)."""
    env = agent.env
    agent.eval()
    heights = []
    pgs = []
    obs = env.get_obs()
    agent.pre_collect_step(0)
    obs = agent.add_agent_info_to_obs(obs)
    obs_td = agent.obs_dict_to_tensordict(obs)
    with torch.no_grad():
        for step_idx in range(max_steps):
            outs = agent.model(obs_td)
            actions = outs.get("mean_action", outs.get("action"))
            obs, _rew, dones, _term, _extra = env.step(actions)
            agent.pre_collect_step(step_idx + 1)
            obs = agent.add_agent_info_to_obs(obs)
            obs_td = agent.obs_dict_to_tensordict(obs)
            root = env.simulator.get_root_state()
            heights.append(float(root.root_pos[0, 2].item()))
            pgs.append(projected_gravity_horizontal(root.root_rot))
            if bool(dones.any().item()):
                break
    return {
        "steps": len(heights),
        "final_height": heights[-1] if heights else float("nan"),
        "min_height": min(heights) if heights else float("nan"),
        "final_pg_h": pgs[-1] if pgs else float("nan"),
        "max_pg_h": max(pgs) if pgs else float("nan"),
        "terminated_early": len(heights) < max_steps,
    }


def render_pair(agent, cond: KickCondition, out_dir: Path, max_steps: int) -> None:
    env = agent.env
    original_reset = env.reset

    def reset_with_kick(*args, **kwargs):
        obs, info = original_reset(*args, **kwargs)
        env_ids = args[0] if args else torch.arange(env.num_envs, device=env.device)
        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
        apply_root_orientation_kick(env, env_ids, cond)
        return env.get_obs(), info

    model, data = load_mujoco_oracle(mjcf_path_from_robot_config(env.robot_config))
    rt = round_trip_matches_genesis_env(env, model, data)
    if not rt.passed:
        raise RuntimeError(rt.evidence)

    env.reset = reset_with_kick
    try:
        traj = record_mean_action_poses(agent, max_steps=max_steps)
    finally:
        env.reset = original_reset

    out_dir.mkdir(parents=True, exist_ok=True)
    render_front_and_side(
        model, data, traj.root_pos, traj.root_rot, traj.dof_pos, out_dir=out_dir
    )


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    agent, env, _ = load_inference_agent(
        CHECKPOINT, simulator="genesis", num_envs=1, headless=True
    )
    report: dict = {"checkpoint": str(CHECKPOINT.resolve())}
    try:
        env_ids = torch.tensor([0], device=env.device, dtype=torch.long)
        env.reset()

        root0 = env.simulator.get_root_state(env_ids).root_rot
        report["clean_reset_orientation"] = _approx_rpy_deg(root0)
        local_x = torch.tensor([[1.0, 0.0, 0.0]], device=env.device)
        local_y = torch.tensor([[0.0, 1.0, 0.0]], device=env.device)
        wx = _world_axis_unit(root0, local_x)[0].detach().cpu().tolist()
        wy = _world_axis_unit(root0, local_y)[0].detach().cpu().tolist()
        report["body_x_in_world"] = wx
        report["body_y_in_world"] = wy
        report["kick_impl"] = {
            "composition": "world_left = quat_mul(kick, root_rot)",
            "roll_axis_world_or_local": "kick axis is FIXED world X=[1,0,0] / Y=[0,1,0]",
            "note": "If clean root is not upright, world ±roll yield unequal |pg|.",
        }
        report["stance_at_clean_reset"] = stance_geometry(env)

        # Symmetry of |pg| under ± kicks for both compositions
        sym = {"world_left": [], "body_right": []}
        for composition in ("world_left", "body_right"):
            for amp in ROLL_PAIRS_DEG:
                for sign in (1.0, -1.0):
                    env.reset()
                    after = apply_kick_composition(
                        env,
                        env_ids,
                        axis="roll",
                        amplitude_deg=sign * amp,
                        composition=composition,
                    )
                    sym[composition].append(
                        {
                            "name": f"roll_{'+' if sign > 0 else '-'}{int(amp)}",
                            "amplitude_deg": sign * amp,
                            **after,
                        }
                    )
        report["pg_after_kick_by_composition"] = sym

        # For each amp, |pg(+)| vs |pg(-)| ratio
        ratios = {}
        for composition, rows in sym.items():
            by_amp: dict[float, dict] = {}
            for row in rows:
                a = abs(row["amplitude_deg"])
                by_amp.setdefault(a, {})[row["amplitude_deg"]] = row["pg_horizontal"]
            ratios[composition] = {
                str(a): {
                    "pg_plus": by_amp[a][a],
                    "pg_minus": by_amp[a][-a],
                    "abs_diff": abs(by_amp[a][a] - by_amp[a][-a]),
                    "symmetric_within_0_05": abs(by_amp[a][a] - by_amp[a][-a]) < 0.05,
                }
                for a in by_amp
            }
        report["roll_pg_symmetry"] = ratios

        # Mirrored policy rollouts under CURRENT (world_left) kick — same reset path
        rollouts = []
        for amp in ROLL_PAIRS_DEG:
            for sign, tag in ((1.0, "+"), (-1.0, "-")):
                cond = KickCondition(
                    name=f"roll_{tag}{int(amp)}",
                    axis="roll",
                    amplitude_deg=sign * amp,
                )
                env.reset()
                apply_root_orientation_kick(env, env_ids, cond)
                # Re-get obs after kick (reset already returned obs before kick in margin;
                # here we kick after reset then refresh obs via get_obs)
                _ = env.get_obs()
                metrics = short_rollout_gt_proxy(agent, MAX_ROLLOUT_STEPS)
                rollouts.append({"condition": cond.name, **metrics})
        report["mirrored_roll_rollouts_world_left"] = rollouts

        # Also body-right ±5 only — does asymmetry vanish?
        body_rollouts = []
        for sign, tag in ((1.0, "+"), (-1.0, "-")):
            env.reset()
            apply_kick_composition(
                env, env_ids, axis="roll", amplitude_deg=sign * 5.0, composition="body_right"
            )
            _ = env.get_obs()
            metrics = short_rollout_gt_proxy(agent, MAX_ROLLOUT_STEPS)
            body_rollouts.append({"condition": f"body_roll_{tag}5", **metrics})
        report["mirrored_roll_rollouts_body_right_5deg"] = body_rollouts

        out_json = OUT_DIR / "asymmetry_report.json"
        out_json.write_text(json.dumps(report, indent=2))
        print(f"wrote {out_json}")

        # Render mirrored ±5 and ±10 under world_left (current eval) + body_right ±5
        for amp in (5.0, 10.0):
            for sign, tag in ((1.0, "+"), (-1.0, "-")):
                cond = KickCondition(
                    name=f"roll_{tag}{int(amp)}",
                    axis="roll",
                    amplitude_deg=sign * amp,
                )
                dest = OUT_DIR / "visual_world_left" / cond.name
                print(f"rendering {cond.name} -> {dest}")
                render_pair(agent, cond, dest, max_steps=min(MAX_ROLLOUT_STEPS, 180))

        print("\n=== SUMMARY ===")
        print("clean:", report["clean_reset_orientation"])
        print("stance L-R force delta:", report["stance_at_clean_reset"]["left_minus_right_force"])
        print("world_left symmetry:", ratios["world_left"])
        print("body_right symmetry:", ratios["body_right"])
        for r in rollouts:
            print(
                f"  {r['condition']}: steps={r['steps']} min_h={r['min_height']:.3f} "
                f"max_pg={r['max_pg_h']:.3f} early={r['terminated_early']}"
            )
    finally:
        shutdown_env(env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
