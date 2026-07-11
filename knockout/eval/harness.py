"""Shared Genesis backend fixture for eval-gate checks -- the only module in
knockout/eval that touches the Genesis backend directly. Every check binds
simulator state by name via KinematicInfo, never by position."""
from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from pathlib import Path

# Genesis's own OSMesa/EGL offscreen renderer fails on this WSL2 setup unless
# this is set before any Genesis scene build (CLAUDE.md WSL2 headless-render
# gotcha). Set once here, at harness import time, so every caller (tests and
# the tools/eval/ CLIs alike) gets it without needing to remember it.
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
# MuJoCo's own offscreen GL context (separate from the PYOPENGL_PLATFORM
# fix above) defaults to EGL, which also fails on this WSL2 setup, and its
# backend is locked in at mujoco's own import time -- confirmed empirically:
# setting this later, e.g. inside render.py, is too late, since
# protomotions.components.pose_lib (imported below) already imports mujoco
# at module level. Must be set here, before that import.
os.environ.setdefault("MUJOCO_GL", "osmesa")

import genesis as gs
import numpy as np
import torch

from protomotions.components.motion_lib import MotionLib, MotionLibConfig
from protomotions.components.pose_lib import KinematicInfo
from protomotions.components.scene_lib import SceneLibConfig
from protomotions.components.terrains.config import TerrainConfig
from protomotions.envs.base_env.config import EnvConfig
from protomotions.envs.base_env.env import BaseEnv
from protomotions.envs.control.kinematic_replay_control import KinematicReplayControlConfig
from protomotions.envs.motion_manager.config import MimicMotionManagerConfig
from protomotions.robot_configs.base import RobotConfig
from protomotions.robot_configs.factory import robot_config as _build_robot_config
from protomotions.simulator.base_simulator.simulator_state import (
    ResetState,
    RobotState,
    StateConversion,
)
from protomotions.simulator.factory import simulator_config as build_simulator_config
from protomotions.simulator.genesis.simulator import GenesisSimulator
from protomotions.utils.component_builder import build_all_components


from knockout.eval.soma23_motion import apply_soma23_left_x_sign_correction

def _patch_genesis_contact_buf_return_type() -> None:
    """GenesisSimulator._get_simulator_bodies_contact_buf (vendored, pristine,
    third_party/ProtoMotions/protomotions/simulator/genesis/simulator.py)
    returns a raw torch.Tensor, but its only caller,
    base_simulator.simulator.get_bodies_contact_buf, unconditionally calls
    .convert_to_common() on the result -- a method only RobotState has. This
    is not opt-in: BaseEnv.__init__ -> _initialize_observations ->
    get_robot_state -> get_binary_body_contacts -> get_bodies_contact_buf
    triggers it unconditionally, so ANY Genesis BaseEnv construction crashes
    without this fix (confirmed empirically on this exact code path).
    Confirmed-correct pattern from a working backend
    (IsaacGymSimulator._get_simulator_bodies_contact_buf,
    third_party/ProtoMotions/protomotions/simulator/isaacgym/simulator.py:1252-1259):
    wrap the raw contact-force tensor in a RobotState with
    state_conversion=StateConversion.SIMULATOR. Applied here as a runtime
    monkeypatch -- never as an edit to the vendored file -- and is idempotent."""
    if getattr(GenesisSimulator, "_contact_buf_return_type_patched", False):
        return

    original_get_contact_buf = GenesisSimulator._get_simulator_bodies_contact_buf

    def _get_simulator_bodies_contact_buf_as_robot_state(self, env_ids=None):
        contact_forces = original_get_contact_buf(self, env_ids)
        return RobotState(
            rigid_body_contact_forces=contact_forces,
            state_conversion=StateConversion.SIMULATOR,
        )

    GenesisSimulator._get_simulator_bodies_contact_buf = (
        _get_simulator_bodies_contact_buf_as_robot_state
    )
    GenesisSimulator._contact_buf_return_type_patched = True


@contextlib.contextmanager
def _protomotions_package_root_cwd():
    """RobotConfig.__post_init__ (third_party/ProtoMotions/protomotions/robot_configs/base.py)
    resolves its MJCF asset path via RobotAssetConfig.asset_root, a relative
    string ("protomotions/data/assets") resolved against the process's
    current working directory -- not the installed package's own location.
    Temporarily cd's into the ProtoMotions checkout root, derived from
    protomotions.__file__ (never a hardcoded path), so RobotConfig
    construction succeeds regardless of the caller's cwd. Restores the
    original cwd even on error."""
    import protomotions

    protomotions_root = Path(protomotions.__file__).resolve().parent.parent
    previous_cwd = os.getcwd()
    os.chdir(protomotions_root)
    try:
        yield
    finally:
        os.chdir(previous_cwd)


def soma23_robot_config(**updates) -> RobotConfig:
    """The single place knockout/eval constructs a soma23 RobotConfig.

    Two cwd-dependent asset lookups exist in the vendored checkout: (1)
    RobotConfig.__post_init__ parses the MJCF for KinematicInfo immediately
    at construction time, and (2) GenesisSimulator separately re-resolves
    robot_config.asset.asset_root/asset_file_name when it later loads the
    same MJCF into the physics scene. This function fixes both in one place:
    it constructs the config inside the cwd-fix context manager (covers #1),
    then rewrites asset_root to an absolute path (covers #2 and any other
    later consumer, e.g. the MuJoCo render oracle), so the returned config is
    safe to use regardless of the calling process's cwd from then on.
    """
    import protomotions

    with _protomotions_package_root_cwd():
        robot_cfg = _build_robot_config("soma23", **updates)

    protomotions_root = Path(protomotions.__file__).resolve().parent.parent
    robot_cfg.asset.asset_root = str(protomotions_root / robot_cfg.asset.asset_root)
    return robot_cfg


def mjcf_path_from_robot_config(robot_config: RobotConfig) -> str:
    """The one place that joins RobotAssetConfig's root/file-name fields into
    a path -- soma23_robot_config() already rewrites asset_root to an
    absolute path, so this is safe regardless of the calling process's cwd."""
    return os.path.join(robot_config.asset.asset_root, robot_config.asset.asset_file_name)


@dataclass
class ClipReplay:
    """A kinematically-replayed clip, one recorded frame per motion frame."""

    rigid_body_pos: torch.Tensor  # [T, num_bodies, 3], COMMON
    rigid_body_rot: torch.Tensor  # [T, num_bodies, 4], COMMON xyzw
    dof_pos: torch.Tensor  # [T, num_dofs], as read back from Genesis
    reference_dof_pos: torch.Tensor  # [T, num_dofs], MotionLib's commanded reference
    motion_times: torch.Tensor  # [T]
    reference_contacts: torch.Tensor | None  # [T, num_bodies] or None


class GenesisEvalSession:
    """Builds a headless Genesis BaseEnv for soma23. Constructor only stores
    arguments; call setup() to build the sim (no side effects in __init__)."""

    def __init__(
        self,
        motion_file: str | None = None,
        device: str = "cuda",
        experiment_name: str = "eval",
        motion_id: int | None = None,
    ):
        # GenesisSimulator.__init__ (vendored) unconditionally calls
        # gs.init(backend=gs.gpu) -- there is no CPU backend for Genesis in
        # this build, regardless of what device is passed elsewhere. Passing
        # "cpu" here causes real tensor-device mismatches once physics runs
        # (confirmed empirically: a CPU-built terrain heightfield indexed by
        # GPU-resident indices crashes inside terrain_utils.get_heights_jit).
        self.motion_file = motion_file
        self.device = device
        self.experiment_name = experiment_name
        # Pins which motion this session's single env replays -- without
        # this, MimicMotionManager.sample_motions() picks a UNIFORM RANDOM
        # motion from the whole library on every reset() and on every
        # clip-loop resample inside KinematicReplayControl.step(), so a
        # multi-motion .pt silently replays a motion unrelated to the one
        # requested (confirmed empirically: env.motion_manager.motion_ids
        # read back as [41] then [28] mid-replay while motion_id=2 was
        # requested). A single-motion .motion/.pt file masks this bug
        # entirely, since random sampling over one option is a no-op --
        # that is NOT evidence the harness was forcing the right motion.
        # See docs/superpowers/specs/2026-07-10-clip-admission-gate-results.md.
        self.motion_id = motion_id
        self.env: BaseEnv | None = None
        self.kinematic_info: KinematicInfo | None = None
        self.dof_index: dict[str, int] = {}
        self.body_index: dict[str, int] = {}

    def setup(self) -> None:
        _patch_genesis_contact_buf_return_type()
        robot_cfg = soma23_robot_config()
        sim_cfg = build_simulator_config(
            "genesis", robot_cfg, headless=True, num_envs=1, experiment_name=self.experiment_name
        )

        control_components = {}
        if self.motion_file is not None:
            control_components = {"kinematic_replay": KinematicReplayControlConfig()}

        env_cfg = EnvConfig(
            control_components=control_components,
            termination_components={},
            observation_components={},
            reward_components={},
            show_terrain_markers=False,
            # KinematicReplayControl.step() calls motion_manager.get_done_tracks(),
            # which only MimicMotionManager implements (the base MotionManager
            # does not) -- confirmed against the vendored checkout. init_start_prob=1.0
            # forces every reset (and every clip-loop resample) to land exactly
            # at motion_time=0 -- required for replay_motion()'s frame-index
            # bookkeeping to stay meaningful.
            motion_manager=MimicMotionManagerConfig(init_start_prob=1.0),
        )
        # GenesisSimulator._add_terrain (vendored, pristine) calls .sum() on
        # terrain_proportions, but TerrainConfig defaults it to a plain
        # Python list -- a confirmed upstream bug on the stock flat-terrain
        # default (terrain.py's own is_flat() correctly uses builtin sum()
        # instead). Worked around here only, by giving it an array-like
        # container instead of patching the vendored file; the proportions
        # values themselves are read from the vendored default, not restated.
        terrain_cfg = TerrainConfig(terrain_proportions=np.array(TerrainConfig().terrain_proportions))
        scene_lib_cfg = SceneLibConfig(scene_file=None)
        motion_lib_cfg = MotionLibConfig(motion_file=self.motion_file)

        components = build_all_components(
            terrain_config=terrain_cfg,
            scene_lib_config=scene_lib_cfg,
            motion_lib_config=motion_lib_cfg,
            simulator_config=sim_cfg,
            robot_config=robot_cfg,
            device=self.device,
        )
        apply_soma23_left_x_sign_correction(
            components["motion_lib"], robot_cfg.kinematic_info.dof_names
        )

        self.env = BaseEnv(
            config=env_cfg,
            robot_config=robot_cfg,
            device=self.device,
            terrain=components["terrain"],
            simulator=components["simulator"],
            scene_lib=components["scene_lib"],
            motion_lib=components["motion_lib"],
        )

        assert isinstance(self.env.simulator, GenesisSimulator), (
            "GenesisEvalSession requires the Genesis backend, got "
            f"{type(self.env.simulator).__name__}"
        )

        self.kinematic_info = robot_cfg.kinematic_info
        self.dof_index = {name: i for i, name in enumerate(self.kinematic_info.dof_names)}
        self.body_index = {name: i for i, name in enumerate(self.kinematic_info.body_names)}

        if (
            self.motion_file is not None
            and self.motion_lib.num_motions() > 1
            and self.motion_id is None
        ):
            raise ValueError(
                f"motion_file has {self.motion_lib.num_motions()} motions; pass motion_id=... "
                "to GenesisEvalSession to pin which clip Genesis replays. Leaving it None "
                "silently samples a random motion (clip-admission false measurement)."
            )

        if self.motion_id is not None:
            # Must run before reset() (below) -- reset() is what triggers
            # the first sample_motions() call that this pins.
            fixed_ids = torch.full(
                (self.env.num_envs,), self.motion_id, dtype=torch.long, device=self.device
            )
            self.env.motion_manager._setup_fixed_motion_ids(fixed_ids)

        self.env.reset()

    @property
    def motion_lib(self) -> MotionLib:
        assert self.env is not None, "call setup() first"
        return self.env.motion_lib

    def _set_kinematic_frame(self, motion_id: int, frame_id: int) -> RobotState:
        """Drive Genesis to an exact motion frame without env.step().

        env.step() with KinematicReplayControl advances motion_times twice per
        call (MimicMotionManager.post_physics_step + control.step), causing
        mid-clip wraps; this bypasses that path entirely."""
        assert self.env is not None, "call setup() first"
        pinned = int(self.env.motion_manager.motion_ids[0].item())
        assert pinned == motion_id, (
            f"motion_id drift mid-replay: expected {motion_id}, got {pinned}"
        )

        ids = torch.tensor([motion_id], dtype=torch.long, device=self.device)
        frame_tensor = torch.tensor([frame_id], dtype=torch.long, device=self.device)
        ref_state = self.motion_lib.get_motion_state_exact_frame(ids, frame_tensor)

        ref_state.dof_vel *= 0
        ref_state.rigid_body_vel *= 0
        ref_state.rigid_body_ang_vel *= 0
        ref_reset_state = ResetState.from_robot_state(ref_state)

        env_ids = torch.arange(self.env.num_envs, dtype=torch.long, device=self.device)
        motion_time = self.motion_lib.motion_dt[motion_id] * frame_id
        ref_object_state = self.env.scene_lib.get_scene_pose(
            env_ids,
            motion_time.unsqueeze(0),
            self.env.config.ref_object_respawn_offset,
        )
        ref_object_state.root_vel = torch.zeros_like(ref_object_state.root_pos)
        ref_object_state.root_ang_vel = torch.zeros_like(ref_object_state.root_pos)

        offset = self.env.get_spawn_to_ref_pose_offset_with_terrain_height_correction(
            ref_reset_state.root_pos[:, None, :], env_ids
        ).squeeze(1)
        ref_reset_state.root_pos += offset

        if self.env.scene_lib.num_scenes() > 0:
            ref_object_state.root_pos += offset.unsqueeze(1)

        self.env.simulator.reset_envs(ref_reset_state, ref_object_state, env_ids)
        return ref_state

    def replay_motion(self, motion_id: int = 0) -> ClipReplay:
        """Replays each motion frame via exact-frame reset (not env.step()).

        KinematicReplayControl.step() plus MimicMotionManager.post_physics_step
        each advance motion_times by one dt, so env.step()-driven replay wraps
        mid-clip; exact-frame drive avoids that."""
        assert self.env is not None, "call setup() first"
        assert self.motion_file is not None, "replay_motion requires a motion_file"
        assert self.motion_id is None or self.motion_id == motion_id, (
            f"replay_motion(motion_id={motion_id}) does not match the motion_id "
            f"({self.motion_id}) this session was pinned to at construction -- "
            "pass motion_id to GenesisEvalSession(...), not just replay_motion(...), "
            "or the env will simulate a different motion than the one requested here."
        )

        num_frames = int(
            self.motion_lib.get_motion_num_frames(torch.tensor([motion_id], device=self.device)).item()
        )
        motion_dt = float(self.motion_lib.motion_dt[motion_id].item())

        pos_frames, rot_frames, dof_frames = [], [], []
        ref_dof_frames, contact_frames, time_frames = [], [], []

        for frame_id in range(num_frames):
            ref_state = self._set_kinematic_frame(motion_id, frame_id)

            body_state = self.env.simulator.get_bodies_state()
            dof_state = self.env.simulator.get_dof_state()
            pos_frames.append(body_state.rigid_body_pos[0].clone())
            rot_frames.append(body_state.rigid_body_rot[0].clone())
            dof_frames.append(dof_state.dof_pos[0].clone())
            ref_dof_frames.append(ref_state.dof_pos[0].clone())
            time_frames.append(
                torch.tensor(frame_id * motion_dt, device=self.device, dtype=torch.float32)
            )
            if ref_state.rigid_body_contacts is not None:
                contact_frames.append(ref_state.rigid_body_contacts[0].clone())

        return ClipReplay(
            rigid_body_pos=torch.stack(pos_frames),
            rigid_body_rot=torch.stack(rot_frames),
            dof_pos=torch.stack(dof_frames),
            reference_dof_pos=torch.stack(ref_dof_frames),
            motion_times=torch.stack(time_frames),
            reference_contacts=torch.stack(contact_frames) if contact_frames else None,
        )

    def close(self) -> None:
        """GenesisSimulator.close() (vendored, pristine) tears down the scene
        but never calls gs.destroy(), so Genesis's own module-global
        _initialized flag stays set -- confirmed empirically: a second
        GenesisEvalSession.setup() in the same process raises "Genesis
        already initialized." gs.destroy() is genesis's own documented reset
        API ("typically the case for unit tests" per its docstring), called
        here rather than patched into the vendored simulator since it is a
        session-lifecycle concern of this harness, not a simulator bug."""
        if self.env is not None:
            self.env.close()
        gs.destroy()
