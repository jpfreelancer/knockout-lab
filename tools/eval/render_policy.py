"""CLI: deterministic policy rollout → MuJoCo oracle front+side visual."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from knockout.eval.gate_profiles import STAND_READINESS_V1
from knockout.eval.checkpoint_eval import (
    load_inference_agent,
    record_mean_action_poses,
    shutdown_env,
)
from knockout.eval.harness import GenesisEvalSession, mjcf_path_from_robot_config
from knockout.eval.render import (
    load_mujoco_oracle,
    render_front_and_side,
    round_trip_matches_genesis,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render deterministic policy rollout via MuJoCo oracle.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--simulator", default="genesis")
    parser.add_argument("--motion-file", default=None)
    parser.add_argument("--gate-profile", default=STAND_READINESS_V1.gate_version)
    args = parser.parse_args()

    run_id = args.checkpoint.resolve().parent.name
    out_dir = args.out_dir or Path("runs/eval") / run_id / "visual"
    out_dir.mkdir(parents=True, exist_ok=True)

    configs_path = args.checkpoint.resolve().parent / "resolved_configs_inference.pt"
    configs = torch.load(configs_path, map_location="cpu", weights_only=False)
    motion_file = args.motion_file or configs["motion_lib"].motion_file

    session = GenesisEvalSession(
        motion_file=motion_file,
        device="cuda",
        motion_id=0,
        gate_version=args.gate_profile,
    )
    session.setup()
    try:
        model, data = load_mujoco_oracle(mjcf_path_from_robot_config(session.env.robot_config))
        rt = round_trip_matches_genesis(session, model, data)
        if not rt.passed:
            raise RuntimeError(f"round_trip_matches_genesis failed: {rt.evidence}")
    finally:
        session.close()

    agent, env, _fabric = load_inference_agent(
        args.checkpoint,
        simulator=args.simulator,
        num_envs=1,
        motion_file=args.motion_file,
        headless=True,
    )
    try:
        max_steps = args.max_steps
        if max_steps is None:
            max_steps = int(getattr(agent.evaluator.config, "max_eval_steps", 600))
        traj = record_mean_action_poses(agent, max_steps=max_steps)
    finally:
        shutdown_env(env)

    outputs = render_front_and_side(
        model, data, traj.root_pos, traj.root_rot, traj.dof_pos, out_dir=out_dir,
    )

    meta = {
        "checkpoint": str(args.checkpoint.resolve()),
        "max_steps": max_steps,
        "outputs": {k: str(v) for k, v in outputs.items()},
    }
    (out_dir / "visual_meta.json").write_text(json.dumps(meta, indent=2))
    for name, path in outputs.items():
        print(f"rendered {name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
