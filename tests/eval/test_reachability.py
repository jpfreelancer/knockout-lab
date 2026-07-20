import torch
from configs.robot.soma23 import soma23_robot_config
from protomotions.envs.action import make_bm_pd_action_config

from knockout.eval.reachability import (
    bm_action_from_dof_targets,
    reachability_verdict,
)


def test_bm_action_inverse_roundtrips_through_bm_pd_action():
    robot_cfg = soma23_robot_config()
    cfg = make_bm_pd_action_config(robot_cfg)
    target = robot_cfg.default_dof_pos.clone() + 0.05
    action = bm_action_from_dof_targets(
        target, cfg["pd_action_offset"], cfg["action_scale"],
    )
    out = cfg["fn"](
        action.unsqueeze(0),
        cfg["pd_action_offset"],
        cfg["action_scale"],
        cfg["stiffness"],
        cfg["damping"],
    )["processed_action"][0]
    assert torch.allclose(out, target, atol=1e-5)


def test_reachability_verdict_followable():
    assert reachability_verdict(0.12, 0.05) == "followable"


def test_reachability_verdict_unreachable_high_relative():
    assert reachability_verdict(0.67, 0.05) == "unreachable"


def test_reachability_verdict_unreachable_fall():
    assert reachability_verdict(0.10, 0.30) == "unreachable"
