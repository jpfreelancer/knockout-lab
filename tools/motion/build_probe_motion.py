"""CLI: subset a packaged MotionLib to selected motion indices."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from knockout.eval.suites.clip_admission import SourceTopology, run_clip_admission
from knockout.motion.provenance import (
    CorrectionProvenance,
    read_provenance,
    sha256_of_file,
    write_provenance,
)
from knockout.motion.subset_motion_lib import subset_motion_lib_file


def build_probe_motion(
    src_pt: str,
    motion_index: int,
    out_pt: Path,
    gate_version: str,
    device: str,
    run_root: Path,
) -> dict:
    parent_provenance = read_provenance(src_pt)
    if parent_provenance is None:
        raise RuntimeError(f"{src_pt} has no correction provenance; cannot subset safely")

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    subset_motion_lib_file(src_pt, [motion_index], str(out_pt))

    result, _ = run_clip_admission(
        motion_file=str(out_pt),
        source_topology=SourceTopology.SOMA_SUBSELECT,
        device=device,
        run_root=run_root,
        motion_id=0,
        gate_version=gate_version,
    )
    write_provenance(
        str(out_pt),
        CorrectionProvenance(
            source_digest=parent_provenance.corrected_digest,
            corrected_digest=sha256_of_file(str(out_pt)),
            correction_algo=f"{parent_provenance.correction_algo}+subset_v1",
            gate_version=gate_version,
            admission_passed=result.passed,
        ),
    )
    return {
        "motion_index": motion_index,
        "out_pt": str(out_pt),
        "admission_passed": result.passed,
        "checks": [
            {"name": check.name, "passed": check.passed, "evidence": check.evidence}
            for check in result.checks
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Subset one motion from a corrected MotionLib and admit it for training.",
    )
    parser.add_argument("--motion-file", required=True, help="Source corrected .pt")
    parser.add_argument("--motion-index", type=int, required=True)
    parser.add_argument("--out-pt", type=Path, required=True)
    parser.add_argument("--gate-version", default="stand_readiness_v1")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run-root", type=Path, default=None)
    args = parser.parse_args()

    run_root = args.run_root or (args.out_pt.parent / "admission")
    summary = build_probe_motion(
        src_pt=args.motion_file,
        motion_index=args.motion_index,
        out_pt=args.out_pt,
        gate_version=args.gate_version,
        device=args.device,
        run_root=run_root,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["admission_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
