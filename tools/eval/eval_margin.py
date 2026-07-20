"""CLI: clean vs root-orientation-kick margin report for a Mimic checkpoint."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from knockout.eval.gate_profiles import STAND_READINESS_V1, get_profile
from knockout.eval.checkpoint_eval import load_inference_agent, shutdown_env
from knockout.eval.margin_eval import (
    DEFAULT_MARGIN_CHECKPOINT,
    KICK_FRAME,
    build_schedule,
    default_margin_out_dir,
    pick_worst_condition,
    render_worst_condition,
    run_margin_eval,
    write_margin_report,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Root-orientation margin eval (report-only).")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_MARGIN_CHECKPOINT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--simulator", default="genesis")
    parser.add_argument("--motion-file", default=None)
    parser.add_argument(
        "--amplitudes-deg",
        default=None,
        help="Comma list override of MARGIN_ROOT_KICK_DEG (calibration / debug only).",
    )
    parser.add_argument("--render-worst", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--gate-profile", default=STAND_READINESS_V1.gate_version)
    args = parser.parse_args()

    out_dir = args.out_dir or default_margin_out_dir(args.checkpoint)
    out_dir.mkdir(parents=True, exist_ok=True)

    amps = None
    if args.amplitudes_deg:
        amps = tuple(float(x) for x in args.amplitudes_deg.split(","))
    schedule = build_schedule(amplitudes_deg=amps)

    agent, env, _fabric = load_inference_agent(
        args.checkpoint,
        simulator=args.simulator,
        num_envs=1,
        motion_file=args.motion_file,
        headless=True,
    )
    try:
        clean, conditions = run_margin_eval(agent, schedule=schedule)
        worst = pick_worst_condition(conditions)
        write_margin_report(
            out_dir / "margin_report.json",
            checkpoint=str(args.checkpoint.resolve()),
            simulator=args.simulator,
            gate_profile=args.gate_profile,
            compare_to_gt_error_m=get_profile(args.gate_profile).tracking_offbaseline_gt_error_max,
            clean=clean,
            conditions=conditions,
            worst_condition=worst,
            human_notes=None,
            kick_frame=KICK_FRAME,
        )
        print(f"wrote {out_dir / 'margin_report.json'}")
        print(
            f"  clean gt_error={clean.get('eval/gt_error/mean')} "
            f"success={clean.get('eval/success_rate')}"
        )
        print(f"  worst={worst}")
        for c in conditions:
            m = c["metrics"]
            print(
                f"  {c['name']}: gt_error={m.get('eval/gt_error/mean')} "
                f"delta={c['delta_gt_error_vs_clean']:.4f} "
                f"success={m.get('eval/success_rate')}"
            )

        if args.render_worst and worst is not None:
            outputs = render_worst_condition(
                agent,
                schedule=schedule,
                worst_name=worst,
                out_dir=out_dir / "visual",
                max_steps=args.max_steps,
            )
            for name, path in outputs.items():
                print(f"rendered {name}: {path}")
    finally:
        shutdown_env(env)
    return 0


if __name__ == "__main__":
    sys.exit(main())
