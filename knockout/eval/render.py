"""Front+side visual gate via the MuJoCo FK/visual oracle (CLAUDE.md: MuJoCo
is the PoseLib FK oracle only, never the training backend). Genesis's own
offscreen camera render fails on this WSL2 (OSMesa/pyrender AssertionError);
physics/validity checks stay on Genesis -- only the pixels come from MuJoCo,
and the oracle is verified against Genesis by a name-keyed round-trip before
any frame is trusted."""
from __future__ import annotations

import os
from pathlib import Path

# The MUJOCO_GL=osmesa headless-render fix (CLAUDE.md) lives in harness.py,
# not here: mujoco's GL backend is locked in at mujoco's own import time, and
# this import is guaranteed to set the env var before mujoco is imported
# below, via harness.py's own protomotions.components.pose_lib import.
# Setting the env var here instead would be too late in any process that
# imported knockout.eval.harness (or anything importing pose_lib) first.
from knockout.eval.harness import GenesisEvalSession, mjcf_path_from_robot_config

import mujoco
import numpy as np
import torch

from knockout.eval.result import CheckResult

FRONT_CAMERA = {"azimuth": 90.0, "elevation": -10.0, "distance": 3.0}
SIDE_CAMERA = {"azimuth": 0.0, "elevation": -10.0, "distance": 3.0}


def load_mujoco_oracle(mjcf_path: str) -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = mujoco.MjModel.from_xml_path(mjcf_path)
    data = mujoco.MjData(model)
    return model, data


def set_pose_from_common_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    root_pos_xyz: torch.Tensor,
    root_rot_xyzw: torch.Tensor,
    dof_pos: torch.Tensor,
) -> None:
    """MuJoCo qpos layout: [root_pos(3), root_quat_wxyz(4), hinge_angles...].
    KinematicInfo.dof_names order matches MuJoCo's own qpos hinge order
    exactly -- verified by pose_lib.py's own test_fk_batch, which assigns the
    same qpos vector directly to physics.data.qpos -- so dof_pos needs no
    reordering here."""
    root_wxyz = root_rot_xyzw[[3, 0, 1, 2]]
    data.qpos[0:3] = root_pos_xyz.detach().cpu().numpy()
    data.qpos[3:7] = root_wxyz.detach().cpu().numpy()
    data.qpos[7:] = dof_pos.detach().cpu().numpy()
    mujoco.mj_forward(model, data)


def round_trip_matches_genesis(
    session: GenesisEvalSession, model: mujoco.MjModel, data: mujoco.MjData, tol: float = 1e-3
) -> CheckResult:
    """Sets a known pose in Genesis, transfers it to the MuJoCo oracle by the
    established qpos layout, and asserts per-body world-position agreement.
    Must pass before any render frame is trusted -- otherwise a DOF mis-order
    or wxyz/xyzw slip makes the render an instrument artifact."""
    from protomotions.simulator.base_simulator.simulator_state import ResetState, StateConversion

    kinematic_info = session.kinematic_info
    device = session.device
    num_dofs = kinematic_info.num_dofs

    torch.manual_seed(0)
    known_dof_pos = (torch.rand(1, num_dofs, device=device) - 0.5) * 0.4
    known_root_pos = torch.tensor(
        [[0.1, -0.2, session.env.robot_config.default_root_height]], device=device
    )
    known_root_rot = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device)

    reset_state = ResetState(
        root_pos=known_root_pos,
        root_rot=known_root_rot,
        root_vel=torch.zeros(1, 3, device=device),
        root_ang_vel=torch.zeros(1, 3, device=device),
        dof_pos=known_dof_pos,
        dof_vel=torch.zeros(1, num_dofs, device=device),
        state_conversion=StateConversion.COMMON,
    )
    session.env.simulator.reset_envs(reset_state, None, torch.tensor([0], device=device))
    genesis_pos = session.env.simulator.get_bodies_state().rigid_body_pos[0].cpu()

    set_pose_from_common_state(
        model, data, known_root_pos[0].cpu(), known_root_rot[0].cpu(), known_dof_pos[0].cpu()
    )
    mujoco_pos = np.zeros((kinematic_info.num_bodies, 3))
    for i, name in enumerate(kinematic_info.body_names):
        mujoco_pos[i] = data.body(name).xpos

    max_error = float(np.abs(genesis_pos.numpy() - mujoco_pos).max())

    return CheckResult(
        name="round_trip_matches_genesis",
        passed=max_error < tol,
        backend="genesis+mujoco_oracle",
        evidence={"max_position_error_m": max_error},
        threshold={"tol_m": tol},
    )


def round_trip_matches_genesis_env(
    env, model: mujoco.MjModel, data: mujoco.MjData, tol: float = 1e-3
) -> CheckResult:
    """Same as round_trip_matches_genesis but uses an already-built BaseEnv.

    Avoids spinning up a second Genesis scene when an inference agent is loaded.
    """
    from protomotions.simulator.base_simulator.simulator_state import ResetState, StateConversion

    kinematic_info = env.robot_config.kinematic_info
    device = env.device
    num_dofs = kinematic_info.num_dofs

    torch.manual_seed(0)
    known_dof_pos = (torch.rand(1, num_dofs, device=device) - 0.5) * 0.4
    known_root_pos = torch.tensor(
        [[0.1, -0.2, env.robot_config.default_root_height]], device=device
    )
    known_root_rot = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device)

    reset_state = ResetState(
        root_pos=known_root_pos,
        root_rot=known_root_rot,
        root_vel=torch.zeros(1, 3, device=device),
        root_ang_vel=torch.zeros(1, 3, device=device),
        dof_pos=known_dof_pos,
        dof_vel=torch.zeros(1, num_dofs, device=device),
        state_conversion=StateConversion.COMMON,
    )
    env.simulator.reset_envs(reset_state, None, torch.tensor([0], device=device))
    genesis_pos = env.simulator.get_bodies_state().rigid_body_pos[0].cpu()

    set_pose_from_common_state(
        model, data, known_root_pos[0].cpu(), known_root_rot[0].cpu(), known_dof_pos[0].cpu()
    )
    mujoco_pos = np.zeros((kinematic_info.num_bodies, 3))
    for i, name in enumerate(kinematic_info.body_names):
        mujoco_pos[i] = data.body(name).xpos

    max_error = float(np.abs(genesis_pos.numpy() - mujoco_pos).max())

    return CheckResult(
        name="round_trip_matches_genesis_env",
        passed=max_error < tol,
        backend="genesis+mujoco_oracle",
        evidence={"max_position_error_m": max_error},
        threshold={"tol_m": tol},
    )


def render_front_and_side(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    replay_root_pos: torch.Tensor,
    replay_root_rot: torch.Tensor,
    replay_dof_pos: torch.Tensor,
    out_dir: Path,
    height: int = 480,
    width: int = 640,
) -> dict[str, Path]:
    """Renders one mp4 per camera preset from a replayed (Genesis) trajectory.
    ProtoMotions ships no front+side preset (single trailing follow-cam only)."""
    from moviepy import ImageSequenceClip

    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}
    num_frames = replay_dof_pos.shape[0]

    for camera_name, preset in [("front", FRONT_CAMERA), ("side", SIDE_CAMERA)]:
        renderer = mujoco.Renderer(model, height=height, width=width)
        cam = mujoco.MjvCamera()
        cam.azimuth = preset["azimuth"]
        cam.elevation = preset["elevation"]
        cam.distance = preset["distance"]

        frames = []
        for t in range(num_frames):
            set_pose_from_common_state(model, data, replay_root_pos[t], replay_root_rot[t], replay_dof_pos[t])
            cam.lookat[:] = data.qpos[0:3]
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render().copy())
        renderer.close()

        clip_path = out_dir / f"{camera_name}.mp4"
        ImageSequenceClip(frames, fps=30).write_videofile(str(clip_path), codec="libx264", logger=None)
        outputs[camera_name] = clip_path

    return outputs
