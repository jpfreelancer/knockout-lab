"""configs/robot/soma23.py is the single soma23 RobotConfig home: absolute
asset_root (cwd-independent), MJCF-derived kinematic_info, importable by
training and eval alike."""
import os
from configs.robot.soma23 import soma23_robot_config, mjcf_path_from_robot_config


def test_robot_config_asset_root_is_absolute_and_exists():
    cfg = soma23_robot_config()
    assert os.path.isabs(cfg.asset.asset_root)
    assert os.path.exists(mjcf_path_from_robot_config(cfg))


def test_robot_config_has_soma23_kinematics():
    cfg = soma23_robot_config()
    assert cfg.kinematic_info.num_bodies == 23
    assert cfg.kinematic_info.num_dofs == 66


def test_harness_reexports_same_factory():
    from knockout.eval import harness
    assert harness.soma23_robot_config is soma23_robot_config
