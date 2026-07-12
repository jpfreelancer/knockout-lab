"""On-disk left-_x correction must exactly reproduce the validated runtime
patch on the get_motion_state path, and be idempotent."""
import torch
from protomotions.components.motion_lib import MotionLib, MotionLibConfig

from configs.robot.soma23 import soma23_robot_config
from knockout.eval.soma23_motion import (
    SOMA23_LEFT_X_DOF_NAMES,
    apply_soma23_left_x_sign_correction,
)
from knockout.motion.left_x_correction import correct_left_x_on_disk
from tests.eval.conftest import make_soma23_left_x_defect_motion_pt


def _state_dof(motion_file, dof_names):
    lib = MotionLib(config=MotionLibConfig(motion_file=motion_file), device="cpu")
    ids = torch.zeros(1, dtype=torch.long)
    times = torch.zeros(1)
    return lib.get_motion_state(ids, times).dof_pos.clone()


def test_on_disk_correction_matches_runtime_patch(tmp_path):
    ki = soma23_robot_config().kinematic_info
    dof_names, body_names = list(ki.dof_names), list(ki.body_names)
    src = make_soma23_left_x_defect_motion_pt(tmp_path)

    ref_lib = MotionLib(config=MotionLibConfig(motion_file=src), device="cpu")
    apply_soma23_left_x_sign_correction(ref_lib, dof_names)
    ids, times = torch.zeros(1, dtype=torch.long), torch.zeros(1)
    runtime_dof = ref_lib.get_motion_state(ids, times).dof_pos.clone()

    corrected = str(tmp_path / "left_x_defect.corrected.pt")
    correct_left_x_on_disk(src, corrected, dof_names, body_names)

    ondisk_dof = _state_dof(corrected, dof_names)
    assert torch.allclose(ondisk_dof, runtime_dof, atol=1e-6), (ondisk_dof - runtime_dof).abs().max()

    raw_dof = _state_dof(src, dof_names)
    idx = [dof_names.index(n) for n in SOMA23_LEFT_X_DOF_NAMES]
    assert not torch.allclose(ondisk_dof[:, idx], raw_dof[:, idx])


def test_double_application_returns_to_raw(tmp_path):
    """The pure transform is deliberately involutive; re-correction protection
    lives at the factory boundary (Task 3), not in this function."""
    ki = soma23_robot_config().kinematic_info
    dof_names, body_names = list(ki.dof_names), list(ki.body_names)
    src = make_soma23_left_x_defect_motion_pt(tmp_path)
    once = str(tmp_path / "c1.pt")
    twice = str(tmp_path / "c2.pt")
    correct_left_x_on_disk(src, once, dof_names, body_names)
    correct_left_x_on_disk(once, twice, dof_names, body_names)
    assert torch.allclose(_state_dof(twice, dof_names), _state_dof(src, dof_names), atol=1e-6)


def test_on_disk_correction_preserves_global_trajectory(tmp_path):
    ki = soma23_robot_config().kinematic_info
    dof_names, body_names = list(ki.dof_names), list(ki.body_names)
    src = make_soma23_left_x_defect_motion_pt(tmp_path)
    corrected = str(tmp_path / "c.pt")
    correct_left_x_on_disk(src, corrected, dof_names, body_names)
    raw = torch.load(src, weights_only=False)
    fixed = torch.load(corrected, weights_only=False)
    assert torch.allclose(raw["gts"], fixed["gts"])
    assert torch.allclose(raw["grs"], fixed["grs"])
