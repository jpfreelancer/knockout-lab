"""CLI: run the obs-faithfulness suite. Hard-crashes (via non-zero exit) on
any failed check."""
import argparse
import sys

from knockout.eval.suites.obs_faithfulness import run_obs_faithfulness


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the obs-faithfulness eval suite.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    result = run_obs_faithfulness(device=args.device)

    for check in result.checks:
        status = "PASS" if check.passed else "FAIL"
        print(f"[{status}] {check.name}: {check.evidence}")

    if not result.passed:
        print("obs_faithfulness: FAILED", file=sys.stderr)
        return 1

    print("obs_faithfulness: PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
