"""Root-orientation margin eval for Mimic checkpoints (report-only)."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from protomotions.simulator.base_simulator.simulator_state import ResetState, StateConversion
from protomotions.utils.rotations import (
    quat_from_angle_axis,
    quat_mul,
    quat_rotate_inverse,
)

# Locked by tools/eval/calibrate_root_kick.py Genesis zero-action calibration
# (2026-07-13 reference frame): all {5,10,15}° reference-centered kicks reach
# geodesic_deg==amp and pass ok_not_instant from the clip reference pose.
MARGIN_ROOT_KICK_DEG: tuple[float, ...] = (5.0, 10.0, 15.0)
MARGIN_AXES: tuple[str, ...] = ("pitch", "roll")
KICK_FRAME = "reference_body"
DEFAULT_MARGIN_CHECKPOINT = Path("runs/stand_short_probe_idle_loop_v2/last.ckpt")


@dataclass(frozen=True)
class KickCondition:
    name: str
    axis: str
    amplitude_deg: float


CLEAN_REFERENCE = KickCondition(name="clean_reference", axis="roll", amplitude_deg=0.0)


def build_schedule(
    amplitudes_deg: Sequence[float] | None = None,
    axes: Sequence[str] | None = None,
) -> list[KickCondition]:
    amps = tuple(amplitudes_deg) if amplitudes_deg is not None else MARGIN_ROOT_KICK_DEG
    ax_list = tuple(axes) if axes is not None else MARGIN_AXES
    out: list[KickCondition] = []
    for axis in ax_list:
        if axis not in ("pitch", "roll"):
            raise ValueError(f"unsupported axis {axis!r}")
        for amp in amps:
            for sign, tag in ((1.0, "+"), (-1.0, "-")):
                signed = sign * float(amp)
                label = int(amp) if float(amp).is_integer() else amp
                out.append(
                    KickCondition(
                        name=f"{axis}_{tag}{label}",
                        axis=axis,
                        amplitude_deg=signed,
                    )
                )
    return out


def kick_quat_xyzw(
    axis: str, amplitude_deg: float, *, device: torch.device | str = "cpu"
) -> torch.Tensor:
    device = torch.device(device)
    angle = torch.tensor([math.radians(amplitude_deg)], device=device)
    if axis == "pitch":
        ax = torch.tensor([[0.0, 1.0, 0.0]], device=device)
    elif axis == "roll":
        ax = torch.tensor([[1.0, 0.0, 0.0]], device=device)
    else:
        raise ValueError(f"axis must be pitch|roll, got {axis!r}")
    return quat_from_angle_axis(angle, ax, w_last=True)


def projected_gravity_horizontal(root_rot_xyzw: torch.Tensor) -> float:
    g = torch.tensor(
        [[0.0, 0.0, -1.0]], device=root_rot_xyzw.device, dtype=root_rot_xyzw.dtype
    )
    pg = quat_rotate_inverse(root_rot_xyzw, g, w_last=True)
    return float(pg[..., :2].norm(dim=-1).mean().item())


def compose_reference_root_kick(
    root_rot_xyzw: torch.Tensor,
    axis: str,
    amplitude_deg: float,
) -> torch.Tensor:
    """Body-axis ±kick about the reference pose (amp 0 = reference unchanged).

    ``root_rot_xyzw`` is the env's actual spawn orientation (the per-env clip
    reference). quat_mul(ref, kick) applies the kick in the reference's body
    frame, so kick(+δ) and kick(-δ) are exact inverse rotations: geodesic
    displacement from the reference is |δ| for both signs, for ANY reference.
    """
    if abs(float(amplitude_deg)) < 1e-12:
        return root_rot_xyzw
    kick = kick_quat_xyzw(axis, amplitude_deg, device=root_rot_xyzw.device)
    if kick.shape[0] != root_rot_xyzw.shape[0]:
        kick = kick.expand(root_rot_xyzw.shape[0], -1)
    return quat_mul(root_rot_xyzw, kick, w_last=True)


def apply_root_orientation_kick(env, env_ids: torch.Tensor, condition: KickCondition) -> float:
    root = env.simulator.get_root_state(env_ids)
    dof = env.simulator.get_dof_state(env_ids)
    new_rot = compose_reference_root_kick(root.root_rot, condition.axis, condition.amplitude_deg)
    n = env_ids.numel()
    num_dofs = dof.dof_pos.shape[-1]
    reset_state = ResetState(
        root_pos=root.root_pos,
        root_rot=new_rot,
        root_vel=torch.zeros(n, 3, device=env.device),
        root_ang_vel=torch.zeros(n, 3, device=env.device),
        dof_pos=dof.dof_pos,
        dof_vel=torch.zeros(n, num_dofs, device=env.device),
        state_conversion=StateConversion.COMMON,
    )
    env.simulator.reset_envs(reset_state, None, env_ids)
    return projected_gravity_horizontal(env.simulator.get_root_state(env_ids).root_rot)


def _wrap_reset(env, original_reset, condition: KickCondition, pg_after: dict):
    def reset_with_kick(*args, **kwargs):
        obs, info = original_reset(*args, **kwargs)
        if args:
            env_ids = args[0]
        else:
            env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
        pg_after["value"] = apply_root_orientation_kick(env, env_ids, condition)
        return env.get_obs(), info

    return reset_with_kick


def default_margin_out_dir(checkpoint: Path, eval_root: Path | None = None) -> Path:
    run_id = checkpoint.resolve().parent.name
    root = eval_root if eval_root is not None else Path("runs/eval")
    return root / run_id / "margin"


def write_margin_report(
    out: Path,
    *,
    checkpoint: str,
    simulator: str,
    gate_profile: str,
    compare_to_gt_error_m: float,
    clean: dict[str, float],
    conditions: list[dict[str, Any]],
    worst_condition: str | None,
    human_notes: str | None,
    kick_frame: str,
) -> dict[str, Any]:
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint": checkpoint,
        "simulator": simulator,
        "gate_profile": gate_profile,
        "kick_frame": kick_frame,
        "compare_to_gt_error_m": float(compare_to_gt_error_m),
        "clean": {k: float(v) for k, v in clean.items()},
        "conditions": conditions,
        "worst_condition": worst_condition,
        "human_notes": human_notes,
    }
    out.write_text(json.dumps(payload, indent=2))
    return payload


def pick_worst_condition(conditions: list[dict[str, Any]]) -> str | None:
    if not conditions:
        return None
    return max(
        conditions,
        key=lambda c: float(c["metrics"]["eval/gt_error/mean"]),
    )["name"]


def _metric_subset(evaluation_log: dict) -> dict[str, float]:
    keys = (
        "eval/gt_error/mean",
        "eval/gt_error/max",
        "eval/gt_error/min",
        "eval/gr_error/mean",
        "eval/max_joint_error/mean",
        "eval/success_rate",
    )
    return {k: float(evaluation_log[k]) for k in keys if k in evaluation_log}


def run_margin_eval(
    agent,
    *,
    schedule: list[KickCondition] | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Reference-clean MimicEvaluator pass, then one kicked pass per schedule entry."""
    from knockout.eval.checkpoint_eval import run_full_eval

    env = agent.env
    conditions_sched = schedule if schedule is not None else build_schedule()
    original_reset = env.reset

    pg_clean = {"value": None}
    env.reset = _wrap_reset(env, original_reset, CLEAN_REFERENCE, pg_clean)
    try:
        clean_log, _, _ = run_full_eval(agent)
    finally:
        env.reset = original_reset
    clean = _metric_subset(clean_log)
    if pg_clean["value"] is not None:
        clean["pg_horizontal_after_kick"] = float(pg_clean["value"])

    results: list[dict[str, Any]] = []

    for cond in conditions_sched:
        pg_after = {"value": None}
        env.reset = _wrap_reset(env, original_reset, cond, pg_after)
        try:
            kicked_log, _, _ = run_full_eval(agent)
        finally:
            env.reset = original_reset

        metrics = _metric_subset(kicked_log)
        delta = metrics.get("eval/gt_error/mean", float("nan")) - clean.get(
            "eval/gt_error/mean", float("nan")
        )
        results.append(
            {
                "name": cond.name,
                "axis": cond.axis,
                "amplitude_deg": cond.amplitude_deg,
                "metrics": metrics,
                "delta_gt_error_vs_clean": float(delta),
                "pg_horizontal_after_kick": pg_after["value"],
            }
        )

    return clean, results


def render_worst_condition(
    agent,
    *,
    schedule: list[KickCondition],
    worst_name: str,
    out_dir: Path,
    max_steps: int | None = None,
) -> dict[str, Path]:
    """Deterministic rollout + MuJoCo visual for the worst kicked condition."""
    from knockout.eval.checkpoint_eval import record_mean_action_poses
    from knockout.eval.harness import mjcf_path_from_robot_config
    from knockout.eval.render import (
        load_mujoco_oracle,
        render_front_and_side,
        round_trip_matches_genesis_env,
    )

    cond = next(c for c in schedule if c.name == worst_name)
    env = agent.env
    original_reset = env.reset

    def reset_with_kick(*args, **kwargs):
        obs, info = original_reset(*args, **kwargs)
        if args:
            env_ids = args[0]
        else:
            env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
        apply_root_orientation_kick(env, env_ids, cond)
        return env.get_obs(), info

    if max_steps is None:
        max_steps = int(getattr(agent.evaluator.config, "max_eval_steps", 600))

    model, data = load_mujoco_oracle(mjcf_path_from_robot_config(env.robot_config))
    rt = round_trip_matches_genesis_env(env, model, data)
    if not rt.passed:
        raise RuntimeError(f"round_trip_matches_genesis_env failed: {rt.evidence}")

    env.reset = reset_with_kick
    try:
        traj = record_mean_action_poses(agent, max_steps=max_steps)
    finally:
        env.reset = original_reset

    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = render_front_and_side(
        model, data, traj.root_pos, traj.root_rot, traj.dof_pos, out_dir=out_dir
    )
    (out_dir / "visual_meta.json").write_text(
        json.dumps(
            {
                "worst_condition": worst_name,
                "max_steps": max_steps,
                "outputs": {k: str(v) for k, v in outputs.items()},
            },
            indent=2,
        )
    )
    return outputs
