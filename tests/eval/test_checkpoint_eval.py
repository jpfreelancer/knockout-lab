import json
from pathlib import Path

import pytest
import torch

from knockout.eval.checkpoint_eval import (
    assert_simulator_is_genesis,
    default_eval_out_path,
    resolve_inference_paths,
    stack_pose_trajectory,
    write_deterministic_eval_json,
)


def test_default_eval_out_path_uses_run_dir_name(tmp_path):
    ckpt = tmp_path / "stand_short_probe_idle_loop_v1" / "last.ckpt"
    ckpt.parent.mkdir()
    ckpt.write_text("x")
    out = default_eval_out_path(ckpt, eval_root=tmp_path / "eval")
    assert out == tmp_path / "eval" / "stand_short_probe_idle_loop_v1" / "deterministic_eval.json"


def test_write_deterministic_eval_json_round_trip(tmp_path):
    out = tmp_path / "deterministic_eval.json"
    payload = write_deterministic_eval_json(
        out,
        evaluation_log={"eval/gt_error/mean": 0.12, "eval/success_rate": 0.9},
        evaluated_score=0.12,
        num_eval_items=1,
        metadata={"checkpoint": "/c/last.ckpt", "simulator": "genesis", "gate_profile": "stand_readiness_v1"},
    )
    loaded = json.loads(out.read_text())
    assert loaded["evaluation_log"]["eval/gt_error/mean"] == 0.12
    assert loaded["num_eval_items"] == 1
    assert payload == loaded


def test_assert_simulator_is_genesis_rejects_other():
    with pytest.raises(ValueError, match="genesis"):
        assert_simulator_is_genesis("mujoco")


def test_resolve_inference_paths_requires_configs(tmp_path):
    ckpt = tmp_path / "last.ckpt"
    ckpt.write_text("x")
    with pytest.raises(FileNotFoundError, match="resolved_configs_inference"):
        resolve_inference_paths(ckpt)


def test_resolve_inference_paths_ok(tmp_path):
    ckpt = tmp_path / "last.ckpt"
    ckpt.write_text("x")
    (tmp_path / "resolved_configs_inference.pt").write_text("x")
    paths = resolve_inference_paths(ckpt)
    assert paths.checkpoint == ckpt.resolve()
    assert paths.resolved_configs_inference.name == "resolved_configs_inference.pt"


def test_stack_pose_trajectory_shapes():
    root_pos = [torch.zeros(3), torch.ones(3)]
    root_rot = [torch.tensor([0.0, 0.0, 0.0, 1.0]), torch.tensor([0.0, 0.0, 0.0, 1.0])]
    dof = [torch.zeros(4), torch.ones(4)]
    traj = stack_pose_trajectory(root_pos, root_rot, dof)
    assert traj.root_pos.shape == (2, 3)
    assert traj.root_rot.shape == (2, 4)
    assert traj.dof_pos.shape == (2, 4)
