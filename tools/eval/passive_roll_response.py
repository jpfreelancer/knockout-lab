"""E1 diagnostic: policy-free passive response to ±roll spawns (Genesis).

Spawns the deterministic reference stand pose offset by the reference-body
roll kick (the exact margin-eval operator), then steps ZERO action (PD holding
default targets) and logs projected-gravity-horizontal + root height per step.
If +delta and -delta passive trajectories are mirror-equal, rig+pose are
symmetric (asymmetry is downstream/policy). If they differ, rig or pose is
asymmetric. Checkpoint-agnostic: the policy is never queried (used only to
build the Genesis env and to size the zero-action tensor).

See docs/superpowers/specs/2026-07-15-roll-negative-recovery-asymmetry-diagnostic-design.md (E1).

Usage:
  source .venv_wsl/bin/activate
  export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
  python -m tools.eval.passive_roll_response
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from protomotions.simulator.base_simulator.simulator_state import ResetState, StateConversion
from protomotions.utils.rotations import quat_rotate_inverse

from knockout.protomotions_ext.genesis_runtime import apply_genesis_integration_shims

apply_genesis_integration_shims()

from knockout.eval.checkpoint_eval import load_inference_agent, shutdown_env
from knockout.eval.margin_eval import compose_reference_root_kick, projected_gravity_horizontal

CHECKPOINT = Path("runs/stand_short_probe_idle_hands_on_back_rsi_v2/last.ckpt")
OUT_DIR = Path("runs/eval/roll_asymmetry_diagnostic_2026-07-15/passive_roll")
MOTION_ID = 0
ROLL_AMPS_DEG = (5.0, 10.0, 15.0)
PASSIVE_STEPS = 200
FALL_FRACTION = 0.5  # min_root_h < FALL_FRACTION * spawn_h => fell


def _reference_state(env):
    st = env.motion_lib.get_motion_state_exact_frame(
        torch.tensor([MOTION_ID], device=env.device),
        torch.tensor([0], device=env.device),
    )
    return st


def _spawn(env, env_ids, root_rot, dof_pos):
    n = env_ids.numel()
    num_dofs = dof_pos.shape[-1]
    reset_state = ResetState(
        root_pos=env.motion_lib.get_motion_state_exact_frame(
            torch.tensor([MOTION_ID], device=env.device),
            torch.tensor([0], device=env.device),
        ).root_pos,
        root_rot=root_rot,
        root_vel=torch.zeros(n, 3, device=env.device),
        root_ang_vel=torch.zeros(n, 3, device=env.device),
        dof_pos=dof_pos,
        dof_vel=torch.zeros(n, num_dofs, device=env.device),
        state_conversion=StateConversion.COMMON,
    )
    env.simulator.reset_envs(reset_state, None, env_ids)


def _passive_rollout(env, zero_action, steps):
    """Drive PURE physics: simulator.step holds PD at the (zero-action) reference
    targets, skipping post_physics_step so mimic tracking-termination never fires.
    Any +delta vs -delta divergence is then rig+pose, not the MDP or the policy."""
    pg_h, root_h = [], []
    env._current_context = None  # rebuild context from the freshly spawned state
    processed = env._process_action(zero_action, env.context)["processed_action"]
    for _ in range(steps):
        env.simulator.step(processed, markers_callback=env.get_markers_state)
        root = env.simulator.get_root_state()
        pg_h.append(projected_gravity_horizontal(root.root_rot))
        root_h.append(float(root.root_pos[0, 2].item()))
    return pg_h, root_h


def _stance_lateral(env, env_ids):
    bodies = env.simulator.get_bodies_state()
    names = list(env.robot_config.kinematic_info.body_names)
    idx = {n: i for i, n in enumerate(names)}
    pos = bodies.rigid_body_pos[0]  # [B,3] world
    root_rot = env.simulator.get_root_state(env_ids).root_rot
    rel = pos - pos[idx["Hips"]].unsqueeze(0)
    local = quat_rotate_inverse(root_rot.expand(rel.shape[0], 4), rel, w_last=True)
    return {
        "LeftFoot_lat": float(local[idx["LeftFoot"], 0]),
        "RightFoot_lat": float(local[idx["RightFoot"], 0]),
        "LeftFoot_half_width": abs(float(local[idx["LeftFoot"], 0])),
        "RightFoot_half_width": abs(float(local[idx["RightFoot"], 0])),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    agent, env, _ = load_inference_agent(
        CHECKPOINT, simulator="genesis", num_envs=1, headless=True
    )
    env_ids = torch.tensor([0], device=env.device, dtype=torch.long)
    report: dict = {"checkpoint": str(CHECKPOINT.resolve()), "motion_id": MOTION_ID,
                    "kick": "reference_body (compose_reference_root_kick)", "action": "zero"}
    try:
        ref = _reference_state(env)
        ref_rot = ref.root_rot.clone()
        ref_dof = ref.dof_pos.clone()
        spawn_h = float(ref.root_pos[0, 2].item())
        report["spawn_height_m"] = round(spawn_h, 4)

        # zero-action tensor sized from a single policy forward (never used for control)
        obs, _ = env.reset()
        agent.pre_collect_step(0)
        obs = agent.add_agent_info_to_obs(obs)
        td = agent.obs_dict_to_tensordict(obs)
        a = agent.model(td).get("mean_action", agent.model(td).get("action"))
        zero_action = torch.zeros_like(a)

        # clean reference spawn: cross-check Genesis stance vs stored gts (E2)
        _spawn(env, env_ids, ref_rot, ref_dof)
        report["spawned_stance_lateral"] = _stance_lateral(env, env_ids)
        report["clean_pg_h"] = round(
            projected_gravity_horizontal(env.simulator.get_root_state(env_ids).root_rot), 4
        )

        conditions = []
        for amp in ROLL_AMPS_DEG:
            for sign in (1.0, -1.0):
                signed = sign * amp
                kicked = compose_reference_root_kick(ref_rot, "roll", signed)
                _spawn(env, env_ids, kicked, ref_dof)
                pg_h, root_h = _passive_rollout(env, zero_action, PASSIVE_STEPS)
                min_h = min(root_h)
                conditions.append({
                    "name": f"roll_{'+' if sign > 0 else '-'}{int(amp)}",
                    "amplitude_deg": signed,
                    "steps_survived": len(root_h),
                    "terminated_early": len(root_h) < PASSIVE_STEPS,
                    "final_pg_h": round(pg_h[-1], 4),
                    "max_pg_h": round(max(pg_h), 4),
                    "min_root_h": round(min_h, 4),
                    "final_root_h": round(root_h[-1], 4),
                    "fell": min_h < FALL_FRACTION * spawn_h,
                    "pg_h_trace": [round(x, 4) for x in pg_h],
                    "root_h_trace": [round(x, 4) for x in root_h],
                })
        report["conditions"] = conditions

        # mirror-equality read per amplitude
        sym = {}
        by_amp = {amp: {} for amp in ROLL_AMPS_DEG}
        for c in conditions:
            by_amp[abs(c["amplitude_deg"])][c["amplitude_deg"]] = c
        for amp in ROLL_AMPS_DEG:
            plus, minus = by_amp[amp][amp], by_amp[amp][-amp]
            sym[str(amp)] = {
                "plus_max_pg_h": plus["max_pg_h"], "minus_max_pg_h": minus["max_pg_h"],
                "max_pg_h_abs_diff": round(abs(plus["max_pg_h"] - minus["max_pg_h"]), 4),
                "plus_min_root_h": plus["min_root_h"], "minus_min_root_h": minus["min_root_h"],
                "min_root_h_abs_diff": round(abs(plus["min_root_h"] - minus["min_root_h"]), 4),
                "plus_fell": plus["fell"], "minus_fell": minus["fell"],
                "mirror_equal_within_band": (
                    abs(plus["max_pg_h"] - minus["max_pg_h"]) < 0.05
                    and abs(plus["min_root_h"] - minus["min_root_h"]) < 0.03
                    and plus["fell"] == minus["fell"]
                ),
            }
        report["mirror_symmetry"] = sym

        (OUT_DIR / "passive_roll_report.json").write_text(json.dumps(report, indent=2))
        print("wrote", OUT_DIR / "passive_roll_report.json")
        print("\nspawned stance lateral:", report["spawned_stance_lateral"])
        print(f"clean pg_h={report['clean_pg_h']} spawn_h={report['spawn_height_m']}")
        print("\n=== passive ±roll (zero action) ===")
        for c in conditions:
            print(f"  {c['name']:9} steps={c['steps_survived']:3} max_pg_h={c['max_pg_h']:.3f} "
                  f"min_root_h={c['min_root_h']:.3f} fell={c['fell']}")
        print("\n=== mirror symmetry ===")
        for amp, s in sym.items():
            print(f"  roll±{amp}: max_pg_h Δ={s['max_pg_h_abs_diff']:.3f} "
                  f"min_root_h Δ={s['min_root_h_abs_diff']:.3f} "
                  f"+fell={s['plus_fell']} -fell={s['minus_fell']} "
                  f"mirror_equal={s['mirror_equal_within_band']}")
    finally:
        shutdown_env(env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
