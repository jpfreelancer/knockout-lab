"""CLI: run Stage-1 probe suite on Genesis."""
import argparse
import sys

from knockout.eval.gate_profiles import get_profile
from knockout.eval.suites.stage1_probes import run_stage1_probes


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage-1 Genesis probe suite.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gate-profile", default="stand_readiness_v1")
    args = parser.parse_args()

    profile = get_profile(args.gate_profile)
    result = run_stage1_probes(device=args.device, gate_profile=profile)

    for check in result.checks:
        status = "PASS" if check.passed else "FAIL"
        print(f"[{status}] {check.name}: {check.evidence}")

    if not result.passed:
        print("stage1_probes: FAILED", file=sys.stderr)
        return 1

    print("stage1_probes: PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
