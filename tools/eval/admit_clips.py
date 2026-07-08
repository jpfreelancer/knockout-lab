"""CLI: run the clip-admission suite against a motion file. Hard-crashes (via
non-zero exit) on any failed check -- this is a short-lived eval tool, not
the training hot loop, so there's no warn-once fallback."""
import argparse
import sys

from knockout.eval.suites.clip_admission import SourceTopology, run_clip_admission


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the clip-admission eval suite.")
    parser.add_argument("--motion-file", required=True, help="Path to a MotionLib .pt file")
    parser.add_argument(
        "--source-topology",
        choices=[t.value for t in SourceTopology],
        default=SourceTopology.SOMA_SUBSELECT.value,
    )
    parser.add_argument(
        "--skip-topology-checks",
        action="store_true",
        help="Only permitted for an already-Genesis-verified soma_subselect source.",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    result = run_clip_admission(
        motion_file=args.motion_file,
        source_topology=SourceTopology(args.source_topology),
        skip_topology_checks=args.skip_topology_checks,
        device=args.device,
    )

    for check in result.checks:
        status = "PASS" if check.passed else "FAIL"
        print(f"[{status}] {check.name}: {check.evidence}")

    if not result.passed:
        print("clip_admission: FAILED", file=sys.stderr)
        return 1

    print("clip_admission: PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
