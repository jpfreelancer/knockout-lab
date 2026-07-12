"""150-epoch stand short-probe launcher with fail-closed preflight."""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from configs.experiment import mimic_stand as exp
from configs.robot.soma23 import soma23_robot_config
from knockout.eval.gate_profiles import get_profile
from knockout.motion.factory import load_training_motion_lib
from knockout.motion.provenance import sha256_of_file


def assert_exact_epochs(
    training_max_steps: int,
    num_envs: int,
    num_steps: int,
    world_size: int,
    expected: int,
) -> None:
    total_envs = num_envs * world_size
    epochs = training_max_steps // total_envs // num_steps
    assert epochs == expected, (
        f"epochs mismatch: resolved {epochs}, expected {expected} "
        f"(training_max_steps={training_max_steps}, num_envs={num_envs}, "
        f"num_steps={num_steps}, world_size={world_size})"
    )


def _copy_override(override_path: Path, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    dest = run_dir / override_path.name
    shutil.copy2(override_path, dest)
    digest = sha256_of_file(str(dest))
    (run_dir / f"{override_path.name}.sha256").write_text(digest)


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch 150-epoch Mimic stand short probe.")
    parser.add_argument("--stand-motion", required=True, help="Corrected stand MotionLib .pt")
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--num-steps", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--experiment-name", default="stand_short_probe")
    parser.add_argument("--override", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    profile = get_profile(exp.GATE_PROFILE)
    dof_names = list(soma23_robot_config().kinematic_info.dof_names)
    load_training_motion_lib(
        args.stand_motion, dof_names, device=args.device, gate_version=profile.gate_version,
    )

    training_max_steps = exp.training_max_steps_for_epochs(
        exp.SHORT_PROBE_EPOCHS, args.num_envs, args.num_steps, args.world_size,
    )
    assert_exact_epochs(
        training_max_steps, args.num_envs, args.num_steps, args.world_size, exp.SHORT_PROBE_EPOCHS,
    )

    run_dir = Path("runs") / args.experiment_name
    if args.override is not None:
        _copy_override(args.override, run_dir)
    (run_dir / "stand_motion.sha256").write_text(sha256_of_file(args.stand_motion))

    train_script = Path("third_party/ProtoMotions/protomotions/train_agent.py")
    cmd = [
        sys.executable, str(train_script),
        "--robot-name", "soma23",
        "--simulator", "genesis",
        "--experiment-path", "configs/experiment/mimic_stand.py",
        "--experiment-name", args.experiment_name,
        "--motion-file", args.stand_motion,
        "--num-envs", str(args.num_envs),
        "--batch-size", str(args.batch_size),
        "--overrides", f"training_max_steps={training_max_steps}",
    ]
    print("Launching:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    resolved = run_dir / "resolved_configs.pt"
    if resolved.exists():
        cfg = torch.load(resolved, weights_only=False)
        tms = cfg.get("agent_config", {}).training_max_steps if hasattr(cfg.get("agent_config", {}), "training_max_steps") else training_max_steps
        assert_exact_epochs(tms, args.num_envs, args.num_steps, args.world_size, exp.SHORT_PROBE_EPOCHS)

    return 0


if __name__ == "__main__":
    sys.exit(main())
