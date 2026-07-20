"""Genesis env construct with BeyondMimic experiment config on soma23."""
from __future__ import annotations

import argparse

from configs.experiment import mimic_walk
from configs.robot.soma23 import soma23_robot_config
from protomotions.envs.base_env.env import BaseEnv
from protomotions.simulator.factory import simulator_config as build_simulator_config
from protomotions.simulator.genesis.simulator import GenesisSimulator
from protomotions.utils.component_builder import build_all_components
from tests.eval.conftest import make_soma23_standing_motion_pt


def test_beyondmimic_genesis_env_construct(tmp_path):
    motion_file = make_soma23_standing_motion_pt(tmp_path)
    args = argparse.Namespace(
        motion_file=motion_file,
        scenes_file=None,
        batch_size=32,
        training_max_steps=1024,
    )
    robot_cfg = soma23_robot_config()
    sim_cfg = build_simulator_config(
        "genesis",
        robot_cfg,
        headless=True,
        num_envs=1,
        experiment_name="bm_wiring_construct",
    )
    mimic_walk.configure_robot_and_simulator(robot_cfg, sim_cfg, args)
    env_cfg = mimic_walk.env_config(robot_cfg, args)
    terrain_cfg = mimic_walk.terrain_config(args)
    motion_lib_cfg = mimic_walk.motion_lib_config(args)
    scene_lib_cfg = mimic_walk.scene_lib_config(args)

    components = build_all_components(
        terrain_config=terrain_cfg,
        scene_lib_config=scene_lib_cfg,
        motion_lib_config=motion_lib_cfg,
        simulator_config=sim_cfg,
        robot_config=robot_cfg,
        device="cuda",
    )
    env = BaseEnv(
        config=env_cfg,
        robot_config=robot_cfg,
        device="cuda",
        terrain=components["terrain"],
        simulator=components["simulator"],
        scene_lib=components["scene_lib"],
        motion_lib=components["motion_lib"],
    )
    try:
        assert isinstance(env.simulator, GenesisSimulator)
    finally:
        if hasattr(env, "close"):
            env.close()
