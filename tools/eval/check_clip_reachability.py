"""D1: open-loop BeyondMimic PD reachability + ref-contact plausibility on Genesis."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from configs.experiment import mimic_walk
from configs.robot.soma23 import soma23_robot_config
from knockout.eval.checks.clip_kinematics import (
    reference_contacts_feet_alternate,
    reference_contacts_nonempty_stance,
    reference_contacts_present,
)
from knockout.eval.harness import GenesisEvalSession
from knockout.eval.reachability import (
    ANCHOR_FALL_THRESHOLD_M,
    ReachabilityReport,
    bm_action_from_dof_targets,
    reachability_verdict,
)
from knockout.protomotions_ext.genesis_runtime import ensure_genesis_integration
from protomotions.envs.action import make_bm_pd_action_config
from protomotions.envs.base_env.env import BaseEnv
from protomotions.envs.terminations.tracking import (
    anchor_height_error_value,
    mean_body_pos_error,
    relative_body_pos_max_error,
)
from protomotions.simulator.base_simulator.config import RobotNoiseConfig
from protomotions.simulator.base_simulator.simulator_state import ResetState
from protomotions.simulator.factory import simulator_config as build_simulator_config
from protomotions.simulator.genesis.simulator import GenesisSimulator
from protomotions.utils.component_builder import build_all_components

CONTROL_HZ = 60.0  # soma23: fps=60 / decimation=2 control rate


def _foot_indices(body_index: dict[str, int], robot_cfg) -> tuple[list[int], list[int]]:
    left_names = robot_cfg.common_naming_to_robot_body_names["all_left_foot_bodies"]
    right_names = robot_cfg.common_naming_to_robot_body_names["all_right_foot_bodies"]
    return [body_index[n] for n in left_names], [body_index[n] for n in right_names]


def _anchor_idx(body_index: dict[str, int], robot_cfg) -> int:
    name = robot_cfg.common_naming_to_robot_body_names["torso_body_name"][0]
    return body_index[name]


def _snap_to_frame(env: BaseEnv, motion_id: int, frame_id: int, device: str):
    """Exact-frame kinematic reset — same ResetState path as GenesisEvalSession._set_kinematic_frame."""
    ids = torch.tensor([motion_id], dtype=torch.long, device=device)
    frame_tensor = torch.tensor([frame_id], dtype=torch.long, device=device)
    ref_state = env.motion_lib.get_motion_state_exact_frame(ids, frame_tensor)
    ref_state.dof_vel *= 0
    ref_state.rigid_body_vel *= 0
    ref_state.rigid_body_ang_vel *= 0
    ref_reset_state = ResetState.from_robot_state(ref_state)

    env_ids = torch.arange(env.num_envs, dtype=torch.long, device=device)
    motion_time = env.motion_lib.motion_dt[motion_id] * frame_id
    ref_object_state = env.scene_lib.get_scene_pose(
        env_ids,
        motion_time.unsqueeze(0),
        env.config.ref_object_respawn_offset,
    )
    ref_object_state.root_vel = torch.zeros_like(ref_object_state.root_pos)
    ref_object_state.root_ang_vel = torch.zeros_like(ref_object_state.root_pos)

    offset = env.get_spawn_to_ref_pose_offset_with_terrain_height_correction(
        ref_reset_state.root_pos[:, None, :], env_ids
    ).squeeze(1)
    ref_reset_state.root_pos += offset
    if env.scene_lib.num_scenes() > 0:
        ref_object_state.root_pos += offset.unsqueeze(1)

    env.simulator.reset_envs(ref_reset_state, ref_object_state, env_ids)
    return ref_state


def run_contact_checks(motion_file: str, device: str) -> dict:
    session = GenesisEvalSession(
        motion_file=motion_file,
        device=device,
        gate_version="locomotion_readiness_v1",
        experiment_name="reachability_contacts",
        motion_id=0,
    )
    session.setup()
    try:
        replay = session.replay_motion(0)
        robot_cfg = soma23_robot_config()
        left, right = _foot_indices(session.body_index, robot_cfg)
        results = [
            reference_contacts_present(replay.reference_contacts),
            reference_contacts_nonempty_stance(replay.reference_contacts, left, right),
            reference_contacts_feet_alternate(replay.reference_contacts, left, right),
        ]
        return {
            r.name: {"passed": r.passed, "evidence": r.evidence, "threshold": r.threshold}
            for r in results
        }
    finally:
        session.close()


def mean_ref_anchor_height(motion_lib, anchor_idx: int, device: str) -> float:
    n_frames = int(motion_lib.motion_num_frames[0].item())
    zs: list[float] = []
    for t in range(n_frames):
        ref = motion_lib.get_motion_state_exact_frame(
            torch.zeros(1, dtype=torch.long, device=device),
            torch.tensor([t], device=device),
        )
        zs.append(float(ref.rigid_body_pos[0, anchor_idx, 2].item()))
    return sum(zs) / max(len(zs), 1)


def _aligned_ref_state(env: BaseEnv, motion_ids: torch.Tensor, motion_times: torch.Tensor):
    """Match mimic_control.populate_context — terrain-corrected ref for metric comparison."""
    ref_state = env.motion_lib.get_motion_state(motion_ids, motion_times)
    ref_pos = ref_state.rigid_body_pos.clone()
    ref_pos += env.get_spawn_to_ref_pose_offset_with_terrain_height_correction(ref_pos)
    ref_state.rigid_body_pos = ref_pos
    return ref_state


def run_pd_follow(motion_file: str, device: str) -> dict:
    """Continuous open-loop BM-PD follow; returns metric aggregates + fell + anchor_band."""
    ensure_genesis_integration()
    args = argparse.Namespace(
        motion_file=motion_file, scenes_file=None, batch_size=32, training_max_steps=1024,
    )
    robot_cfg = soma23_robot_config()
    sim_cfg = build_simulator_config(
        "genesis", robot_cfg, headless=True, num_envs=1, experiment_name="reachability_pd",
    )
    mimic_walk.configure_robot_and_simulator(robot_cfg, sim_cfg, args)
    # Diagnostic purity — same disable used by BM inference overrides; not a training change.
    sim_cfg.domain_randomization = None
    robot_cfg.reset_noise = RobotNoiseConfig(
        dof_pos_noise=0.0,
        root_pos_noise=[0.0, 0.0, 0.0],
        root_rot_noise=[0.0, 0.0, 0.0],
        root_vel_noise=[0.0, 0.0, 0.0],
        root_ang_vel_noise=[0.0, 0.0, 0.0],
    )

    env_cfg = mimic_walk.env_config(robot_cfg, args)
    env_cfg.motion_manager.init_start_prob = 1.0
    terrain_cfg = mimic_walk.terrain_config(args)
    motion_lib_cfg = mimic_walk.motion_lib_config(args)
    scene_lib_cfg = mimic_walk.scene_lib_config(args)

    components = build_all_components(
        terrain_config=terrain_cfg,
        scene_lib_config=scene_lib_cfg,
        motion_lib_config=motion_lib_cfg,
        simulator_config=sim_cfg,
        robot_config=robot_cfg,
        device=device,
    )
    env = BaseEnv(
        config=env_cfg,
        robot_config=robot_cfg,
        device=device,
        terrain=components["terrain"],
        simulator=components["simulator"],
        scene_lib=components["scene_lib"],
        motion_lib=components["motion_lib"],
    )
    assert isinstance(env.simulator, GenesisSimulator), (
        f"backend must be Genesis, got {type(env.simulator).__name__}"
    )

    try:
        action_cfg = make_bm_pd_action_config(robot_cfg)
        body_index = {n: i for i, n in enumerate(robot_cfg.kinematic_info.body_names)}
        anchor = _anchor_idx(body_index, robot_cfg)
        motion_lib = env.motion_lib
        n_frames = int(motion_lib.motion_num_frames[0].item())
        motion_dt = float(motion_lib.motion_dt[0].item())
        steps_per_frame = max(1, int(round(motion_dt * CONTROL_HZ)))
        mean_ref_z = mean_ref_anchor_height(motion_lib, anchor, device)
        anchor_band = {
            "mean_ref_anchor_z_m": mean_ref_z,
            "fall_threshold_m": ANCHOR_FALL_THRESHOLD_M,
            "anchor_band_meaningful": mean_ref_z > 2 * ANCHOR_FALL_THRESHOLD_M,
            "torso_body_name": robot_cfg.common_naming_to_robot_body_names["torso_body_name"][0],
        }

        env.motion_manager._setup_fixed_motion_ids(
            torch.zeros(env.num_envs, dtype=torch.long, device=device)
        )
        env.reset()
        _snap_to_frame(env, motion_id=0, frame_id=0, device=device)

        offset = action_cfg["pd_action_offset"].to(device)
        scale = action_cfg["action_scale"].to(device)
        gt_errs: list[float] = []
        rel_errs: list[float] = []
        anchor_errs: list[float] = []
        fell = False

        for t in range(1, n_frames):
            ref_targets = motion_lib.get_motion_state_exact_frame(
                torch.zeros(1, dtype=torch.long, device=device),
                torch.tensor([t], device=device),
            )
            action = bm_action_from_dof_targets(
                ref_targets.dof_pos[0], offset, scale,
            ).unsqueeze(0)
            for _ in range(steps_per_frame):
                env.step(action)

            motion_ids = env.motion_manager.motion_ids
            motion_times = env.motion_manager.motion_times
            ref = _aligned_ref_state(env, motion_ids, motion_times)

            cur = env.simulator.get_bodies_state()
            cur_pos = cur.rigid_body_pos
            cur_rot = cur.rigid_body_rot
            gt = mean_body_pos_error(cur_pos, ref.rigid_body_pos)
            rel = relative_body_pos_max_error(
                cur_pos,
                ref.rigid_body_pos,
                cur_pos[:, anchor, :],
                cur_rot[:, anchor, :],
                ref.rigid_body_rot,
                anchor,
            )
            ah = anchor_height_error_value(cur_pos[:, anchor, :], ref.rigid_body_pos, anchor)
            gt_errs.append(float(gt[0].item()))
            rel_errs.append(float(rel[0].item()))
            ah_val = float(ah[0].item())
            anchor_errs.append(ah_val)
            if ah_val > ANCHOR_FALL_THRESHOLD_M:
                fell = True
                break

        return {
            "num_frames": n_frames,
            "steps_per_frame": steps_per_frame,
            "mean_gt_error": sum(gt_errs) / max(len(gt_errs), 1),
            "max_gt_error": max(gt_errs) if gt_errs else float("inf"),
            "mean_relative_body_pos": sum(rel_errs) / max(len(rel_errs), 1),
            "max_anchor_height_error": max(anchor_errs) if anchor_errs else float("inf"),
            "fell": fell,
            "anchor_band": anchor_band,
            "backend": "genesis",
        }
    finally:
        if hasattr(env, "close"):
            env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="D1 walk-clip reachability diagnostic")
    parser.add_argument("--motion-file", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    contacts = run_contact_checks(args.motion_file, args.device)
    contacts_ok = all(v["passed"] for v in contacts.values())
    pd = run_pd_follow(args.motion_file, args.device)

    verdict = (
        "unreachable"
        if not contacts_ok
        else reachability_verdict(pd["mean_relative_body_pos"], pd["max_anchor_height_error"])
    )
    if pd["fell"]:
        verdict = "unreachable"

    report = ReachabilityReport(
        motion_file=str(Path(args.motion_file).resolve()),
        num_frames=pd["num_frames"],
        steps_per_frame=pd["steps_per_frame"],
        mean_gt_error=pd["mean_gt_error"],
        max_gt_error=pd["max_gt_error"],
        mean_relative_body_pos=pd["mean_relative_body_pos"],
        max_anchor_height_error=pd["max_anchor_height_error"],
        fell=pd["fell"],
        verdict=verdict,
        contacts=contacts,
        anchor_band=pd["anchor_band"],
        backend=pd["backend"],
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "reachability_report.json"
    out.write_text(json.dumps(report.to_dict(), indent=2))
    print(f"wrote {out}")
    print(
        f"verdict={report.verdict} mean_gt={report.mean_gt_error:.4f} "
        f"max_ah={report.max_anchor_height_error:.4f} fell={report.fell}"
    )
    return 0 if report.verdict == "followable" else 2


if __name__ == "__main__":
    sys.exit(main())
