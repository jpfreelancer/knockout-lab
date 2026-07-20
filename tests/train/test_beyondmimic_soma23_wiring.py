"""Pre-run faithfulness: BeyondMimic robot-side wiring resolves on soma23.

Design §7: foot contact groups, torso anchor, BM PD action config.
Resolved body names must be ⊆ kinematic_info.body_names (MJCF truth).
Do not silently remap G1 names onto soma23."""
import argparse

from configs.robot.soma23 import soma23_robot_config
from examples.experiments.mimic.mlp_bm_l2c2 import configure_robot_and_simulator
from protomotions.envs.action import make_bm_pd_action_config
from protomotions.simulator.factory import simulator_config as build_simulator_config


def _body_names(robot_cfg):
    return set(robot_cfg.kinematic_info.body_names)


def test_beyondmimic_required_common_names_resolve_to_mjcf_bodies():
    robot_cfg = soma23_robot_config()
    bodies = _body_names(robot_cfg)
    for key in (
        "all_left_foot_bodies",
        "all_right_foot_bodies",
        "torso_body_name",
    ):
        names = robot_cfg.common_naming_to_robot_body_names[key]
        assert names, f"soma23 missing common_naming key {key}"
        missing = [n for n in names if n not in bodies]
        assert not missing, f"{key} names not in MJCF body list: {missing}"


def test_beyondmimic_configure_resolves_contact_bodies_on_soma23():
    robot_cfg = soma23_robot_config()
    simulator_cfg = build_simulator_config(
        "genesis",
        robot_cfg,
        headless=True,
        num_envs=1,
        experiment_name="bm_wiring_check",
    )
    configure_robot_and_simulator(robot_cfg, simulator_cfg, argparse.Namespace())
    bodies = _body_names(robot_cfg)
    missing = [n for n in robot_cfg.contact_bodies if n not in bodies]
    assert not missing, f"contact_bodies not in MJCF: {missing}"
    com_bodies = simulator_cfg.domain_randomization.center_of_mass.body_names
    missing_com = [n for n in com_bodies if n not in bodies]
    assert not missing_com, f"COM DR bodies not in MJCF: {missing_com}"


def test_beyondmimic_pd_action_config_builds_for_soma23():
    robot_cfg = soma23_robot_config()
    action_cfg = make_bm_pd_action_config(robot_cfg)
    assert action_cfg is not None
