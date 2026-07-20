"""Short-probe launcher with fail-closed preflight."""
from __future__ import annotations

import argparse
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from configs.robot.soma23 import soma23_robot_config
from knockout.eval.gate_profiles import get_profile
from knockout.motion.factory import load_training_motion_lib
from knockout.motion.provenance import sha256_of_file

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTO_ROOT = REPO_ROOT / "third_party" / "ProtoMotions"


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


def _wire_train_output_to_runs(experiment_name: str) -> Path:
    """ProtoMotions writes to results/<name> under PROTO_ROOT cwd; symlink that to runs/."""
    run_dir = REPO_ROOT / "runs" / experiment_name
    run_dir.mkdir(parents=True, exist_ok=True)
    results_parent = PROTO_ROOT / "results"
    results_parent.mkdir(parents=True, exist_ok=True)
    link = results_parent / experiment_name
    if link.is_symlink():
        if link.resolve() != run_dir.resolve():
            link.unlink()
            link.symlink_to(run_dir, target_is_directory=True)
    elif link.exists():
        raise RuntimeError(
            f"Training artifact path {link} already exists under third_party (not a symlink). "
            f"Move or remove it; run outputs belong in {run_dir}."
        )
    else:
        link.symlink_to(run_dir, target_is_directory=True)
    return run_dir


def _copy_override(override_path: Path, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    dest = run_dir / override_path.name
    shutil.copy2(override_path, dest)
    digest = sha256_of_file(str(dest))
    (run_dir / f"{override_path.name}.sha256").write_text(digest)


def resolve_experiment(module_dotted: str):
    """Import an experiment module by dotted path; return (module, file_path)."""
    module = importlib.import_module(module_dotted)
    return module, Path(module.__file__).resolve()


def _resolve_motion_file(args: argparse.Namespace) -> str:
    if args.motion_file is not None:
        return args.motion_file
    if args.stand_motion is not None:
        return args.stand_motion
    raise SystemExit("error: --motion-file is required (or deprecated --stand-motion)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch a Mimic short probe.")
    parser.add_argument(
        "--motion-file",
        default=None,
        help="Corrected MotionLib .pt for training",
    )
    parser.add_argument(
        "--stand-motion",
        default=None,
        help="Deprecated alias for --motion-file (stand-era name).",
    )
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--num-steps", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override probe epoch count; default = experiment SHORT_PROBE_EPOCHS. "
        "Does not mutate the shared constant.",
    )
    parser.add_argument("--experiment-name", default="short_probe")
    parser.add_argument(
        "--experiment-module",
        default="configs.experiment.mimic_stand",
        help="Dotted path to the experiment module (default: plain-Mimic stand).",
    )
    parser.add_argument("--override", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    motion_path = _resolve_motion_file(args)

    exp, experiment_path = resolve_experiment(args.experiment_module)
    profile = get_profile(exp.GATE_PROFILE)
    dof_names = list(soma23_robot_config().kinematic_info.dof_names)
    load_training_motion_lib(
        motion_path, dof_names, device=args.device, gate_version=profile.gate_version,
    )

    epochs = args.epochs if args.epochs is not None else exp.SHORT_PROBE_EPOCHS
    training_max_steps = exp.training_max_steps_for_epochs(
        epochs, args.num_envs, args.num_steps, args.world_size,
    )
    assert_exact_epochs(
        training_max_steps, args.num_envs, args.num_steps, args.world_size, epochs,
    )

    run_dir = _wire_train_output_to_runs(args.experiment_name)
    motion_file = Path(motion_path).resolve()

    if args.override is not None:
        _copy_override(args.override, run_dir)
    (run_dir / "motion.sha256").write_text(sha256_of_file(str(motion_file)))

    train_script = PROTO_ROOT / "protomotions" / "train_agent.py"
    overrides = exp.build_train_overrides(
        args.num_envs, args.num_steps, args.world_size, epochs=epochs,
    )
    cmd = [
        sys.executable, str(train_script),
        "--robot-name", "soma23",
        "--simulator", "genesis",
        "--experiment-path", str(experiment_path),
        "--experiment-name", args.experiment_name,
        "--motion-file", str(motion_file),
        "--num-envs", str(args.num_envs),
        "--batch-size", str(args.batch_size),
        "--overrides", *overrides,
    ]
    env = os.environ.copy()
    pythonpath = [str(REPO_ROOT), str(PROTO_ROOT / "examples")]
    existing = env.get("PYTHONPATH", "")
    if existing:
        pythonpath.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)

    print("Launching:", " ".join(cmd))
    print(f"cwd: {PROTO_ROOT}")
    subprocess.run(cmd, check=True, cwd=PROTO_ROOT, env=env)

    resolved = run_dir / "resolved_configs.pt"
    if resolved.exists():
        cfg = torch.load(resolved, weights_only=False)
        agent_cfg = cfg.get("agent") or cfg.get("agent_config")
        resolved_steps = agent_cfg.num_steps
        assert resolved_steps == args.num_steps, (
            f"num_steps mismatch: resolved {resolved_steps}, expected {args.num_steps}"
        )
        tms = agent_cfg.training_max_steps
        assert_exact_epochs(
            tms, args.num_envs, resolved_steps, args.world_size, epochs,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
