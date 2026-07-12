"""CLI: deterministic MimicEvaluator pass on a training checkpoint."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from configs.experiment.mimic_stand import GATE_PROFILE
from knockout.eval.checkpoint_eval import (
    default_eval_out_path,
    load_inference_agent,
    run_full_eval,
    shutdown_env,
    write_deterministic_eval_json,
)
from knockout.eval.gate_profiles import get_profile


def main() -> int:
    parser = argparse.ArgumentParser(description="Run deterministic MimicEvaluator on a checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--simulator", default="genesis")
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--motion-file", default=None)
    args = parser.parse_args()

    out = args.out or default_eval_out_path(args.checkpoint)
    agent, env, _fabric = load_inference_agent(
        args.checkpoint,
        simulator=args.simulator,
        num_envs=args.num_envs,
        motion_file=args.motion_file,
        headless=True,
    )
    try:
        evaluation_log, evaluated_score, num_eval_items = run_full_eval(agent)
    finally:
        shutdown_env(env)

    write_deterministic_eval_json(
        out,
        evaluation_log=evaluation_log,
        evaluated_score=evaluated_score,
        num_eval_items=num_eval_items,
        metadata={
            "checkpoint": str(args.checkpoint.resolve()),
            "simulator": args.simulator,
            "gate_profile": GATE_PROFILE,
            "tracking_offbaseline_gt_error_max": get_profile(GATE_PROFILE).tracking_offbaseline_gt_error_max,
        },
    )
    print(f"wrote {out}")
    for key in ("eval/gt_error/mean", "eval/success_rate"):
        if key in evaluation_log:
            print(f"  {key}: {evaluation_log[key]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
