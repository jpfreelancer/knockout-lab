"""Unit tests for soma23 MotionLib sign correction."""
from knockout.eval.soma23_motion import apply_soma23_left_x_sign_correction
from tests.eval.conftest import make_soma23_standing_motion_pt


def test_apply_soma23_left_x_sign_correction_is_idempotent(tmp_path):
    from protomotions.components.motion_lib import MotionLib, MotionLibConfig

    from knockout.eval.harness import soma23_robot_config

    motion_file = make_soma23_standing_motion_pt(tmp_path)
    dof_names = soma23_robot_config().kinematic_info.dof_names
    motion_lib = MotionLib(config=MotionLibConfig(motion_file=motion_file), device="cpu")

    apply_soma23_left_x_sign_correction(motion_lib, dof_names)
    first = motion_lib.get_motion_state_exact_frame.__name__
    apply_soma23_left_x_sign_correction(motion_lib, dof_names)
    second = motion_lib.get_motion_state_exact_frame.__name__

    assert first == second
    assert getattr(motion_lib, "_soma23_left_x_corrected", False)
