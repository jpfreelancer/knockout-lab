"""CLI: correct a packaged MotionLib on disk, admit each clip, emit stand set."""
import argparse
import json
import sys
from pathlib import Path

from knockout.motion.correct_and_admit_lib import build_stand_set


def main() -> int:
    parser = argparse.ArgumentParser(description="Correct, admit, and build stand-set manifest.")
    parser.add_argument("--motion-file", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gate-version", default="stand_readiness_v1")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    manifest = build_stand_set(
        args.motion_file, args.out_dir, gate_version=args.gate_version, device=args.device,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
