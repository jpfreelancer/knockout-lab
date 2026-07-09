"""CLI: run the clip-admission suite against a motion file. Hard-crashes (via
non-zero exit) on any failed check -- this is a short-lived eval tool, not
the training hot loop, so there's no warn-once fallback."""
import argparse
import sys
from pathlib import Path

from knockout.eval.harness import ClipReplay, mjcf_path_from_robot_config, soma23_robot_config
from knockout.eval.render import load_mujoco_oracle, render_front_and_side
from knockout.eval.suites.clip_admission import SourceTopology, run_clip_admission


def _render_admitted_clip(replay: ClipReplay, render_dir: Path) -> dict[str, Path]:
    """Renders the already-admitted replay via the MuJoCo visual oracle --
    reuses the ClipReplay run_clip_admission already computed instead of
    replaying the clip through Genesis a second time."""
    mjcf_path = mjcf_path_from_robot_config(soma23_robot_config())
    model, data = load_mujoco_oracle(mjcf_path)
    return render_front_and_side(
        model,
        data,
        replay.rigid_body_pos[:, 0, :],
        replay.rigid_body_rot[:, 0, :],
        replay.dof_pos,
        out_dir=render_dir,
    )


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
    parser.add_argument("--motion-index", type=int, default=0, help="Motion index within the file to admit.")
    parser.add_argument(
        "--run-root",
        type=Path,
        default=None,
        help="Directory the suite's result.json is written under (default: runs/eval/).",
    )
    parser.add_argument(
        "--render-dir",
        type=Path,
        default=None,
        help="If set and the clip admits, render front+side MP4s of the replay here.",
    )
    args = parser.parse_args()

    result, replay = run_clip_admission(
        motion_file=args.motion_file,
        source_topology=SourceTopology(args.source_topology),
        skip_topology_checks=args.skip_topology_checks,
        device=args.device,
        run_root=args.run_root,
        motion_id=args.motion_index,
    )

    for check in result.checks:
        status = "PASS" if check.passed else "FAIL"
        print(f"[{status}] {check.name}: {check.evidence}")

    if not result.passed:
        print("clip_admission: FAILED", file=sys.stderr)
        return 1

    print("clip_admission: PASSED")

    if args.render_dir is not None:
        assert replay is not None, "a passing suite always replays the clip"
        outputs = _render_admitted_clip(replay, args.render_dir)
        for camera_name, path in outputs.items():
            print(f"rendered {camera_name}: {path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
