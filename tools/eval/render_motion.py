"""CLI: render an arbitrary motion index from a MotionLib via the MuJoCo
visual oracle for human eyeball inspection -- decoupled from clip-admission
pass/fail, since picking the calibration clip (training-pipeline-design.md
Sec 5.2 step 1) and curating combat clips (Sec 4.1) both need to *look at*
a clip before any check has been calibrated against it."""
import argparse
import sys
from pathlib import Path

from knockout.eval.harness import GenesisEvalSession, mjcf_path_from_robot_config
from knockout.eval.render import load_mujoco_oracle, render_front_and_side


def main() -> int:
    parser = argparse.ArgumentParser(description="Render a MotionLib motion index for visual inspection.")
    parser.add_argument("--motion-file", required=True, help="Path to a MotionLib .pt file")
    parser.add_argument("--motion-index", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    session = GenesisEvalSession(
        motion_file=args.motion_file, device=args.device, motion_id=args.motion_index,
        allow_legacy_runtime=True,
    )
    session.setup()
    try:
        replay = session.replay_motion(motion_id=args.motion_index)
        model, data = load_mujoco_oracle(mjcf_path_from_robot_config(session.env.robot_config))
        outputs = render_front_and_side(
            model,
            data,
            replay.rigid_body_pos[:, 0, :],
            replay.rigid_body_rot[:, 0, :],
            replay.dof_pos,
            out_dir=args.out_dir,
        )
    finally:
        session.close()

    for camera_name, path in outputs.items():
        print(f"rendered {camera_name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
