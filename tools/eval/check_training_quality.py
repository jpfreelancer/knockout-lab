"""CLI: advisory training-quality gate from TensorBoard (+ optional det-eval JSON)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from configs.experiment.mimic_stand import GATE_PROFILE
from knockout.eval.gate_profiles import get_profile
from knockout.eval.training_quality import (
    evaluate_training_quality,
    write_training_quality_result,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Advisory training-quality gate (TB parse).")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--deterministic-eval", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--gate-profile", default=GATE_PROFILE)
    parser.add_argument(
        "--hard",
        action="store_true",
        help="Exit non-zero on failed checks (default: advisory — only crash/parse fails hard).",
    )
    args = parser.parse_args()

    profile = get_profile(args.gate_profile)
    det = args.deterministic_eval
    if det is None:
        candidate = Path("runs/eval") / args.run_dir.name / "deterministic_eval.json"
        if candidate.is_file():
            det = candidate

    try:
        suite = evaluate_training_quality(
            args.run_dir,
            profile=profile,
            deterministic_eval_path=det,
            mode="establish_baseline",
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"training-quality gate parse error: {exc}", file=sys.stderr)
        return 2

    out = args.out or (Path("runs/eval") / args.run_dir.name / "training_quality.json")
    write_training_quality_result(
        suite,
        out,
        extra={"advisory": not args.hard, "gate_profile": args.gate_profile, "run_dir": str(args.run_dir)},
    )
    print(f"wrote {out} passed={suite.passed} advisory={not args.hard}")
    for c in suite.checks:
        print(f"  {c.name}: {'PASS' if c.passed else 'FAIL'} evidence={c.evidence}")
    if args.hard and not suite.passed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
