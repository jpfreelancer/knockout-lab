"""Shared fixtures for eval-gate tests."""
from __future__ import annotations

import torch


def make_soma23_standing_motion_pt(tmp_path, num_frames: int = 5, fps: float = 30.0) -> str:
    """Builds a tiny synthetic MotionLib .pt: a static standing soma23 pose
    with both feet planted. Lets harness/suite integration tests exercise the
    real rig dimensions and the real MotionLib load path without depending on
    real mocap data."""
    from protomotions.components.motion_lib import MotionLib

    from knockout.eval.harness import soma23_robot_config

    kinematic_info = soma23_robot_config().kinematic_info
    num_bodies = kinematic_info.num_bodies
    num_dofs = kinematic_info.num_dofs

    motion_lib = MotionLib.empty(device="cpu")
    motion_lib.gts = torch.zeros(num_frames, num_bodies, 3)
    motion_lib.gts[:, :, 2] = 0.95
    motion_lib.grs = torch.zeros(num_frames, num_bodies, 4)
    motion_lib.grs[:, :, 3] = 1.0
    motion_lib.gvs = torch.zeros(num_frames, num_bodies, 3)
    motion_lib.gavs = torch.zeros(num_frames, num_bodies, 3)
    motion_lib.dps = torch.zeros(num_frames, num_dofs)
    motion_lib.dvs = torch.zeros(num_frames, num_dofs)

    contacts = torch.zeros(num_frames, num_bodies)
    foot_names = ["LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"]
    foot_indices = [kinematic_info.body_names.index(name) for name in foot_names]
    contacts[:, foot_indices] = 1.0
    motion_lib.contacts = contacts

    motion_lib.length_starts = torch.tensor([0], dtype=torch.long)
    motion_lib.motion_num_frames = torch.tensor([num_frames], dtype=torch.long)
    motion_lib.motion_dt = torch.tensor([1.0 / fps])
    motion_lib.motion_lengths = torch.tensor([(num_frames - 1) / fps])
    motion_lib.motion_weights = torch.tensor([1.0])
    motion_lib.motion_files = ("synthetic_standing_pose",)

    pt_path = tmp_path / "standing_motion.pt"
    motion_lib.save_to_file(pt_path)
    return str(pt_path)


def make_soma23_standing_motion_pt_no_contacts(
    tmp_path, num_frames: int = 5, fps: float = 30.0
) -> str:
    """Standing pose with all-zero contacts -- MotionLib discards these to None."""
    from protomotions.components.motion_lib import MotionLib

    from knockout.eval.harness import soma23_robot_config

    kinematic_info = soma23_robot_config().kinematic_info
    num_bodies = kinematic_info.num_bodies
    num_dofs = kinematic_info.num_dofs

    motion_lib = MotionLib.empty(device="cpu")
    motion_lib.gts = torch.zeros(num_frames, num_bodies, 3)
    motion_lib.gts[:, :, 2] = 0.95
    motion_lib.grs = torch.zeros(num_frames, num_bodies, 4)
    motion_lib.grs[:, :, 3] = 1.0
    motion_lib.gvs = torch.zeros(num_frames, num_bodies, 3)
    motion_lib.gavs = torch.zeros(num_frames, num_bodies, 3)
    motion_lib.dps = torch.zeros(num_frames, num_dofs)
    motion_lib.dvs = torch.zeros(num_frames, num_dofs)
    motion_lib.contacts = torch.zeros(num_frames, num_bodies)

    motion_lib.length_starts = torch.tensor([0], dtype=torch.long)
    motion_lib.motion_num_frames = torch.tensor([num_frames], dtype=torch.long)
    motion_lib.motion_dt = torch.tensor([1.0 / fps])
    motion_lib.motion_lengths = torch.tensor([(num_frames - 1) / fps])
    motion_lib.motion_weights = torch.tensor([1.0])
    motion_lib.motion_files = ("synthetic_standing_no_contacts",)

    pt_path = tmp_path / "standing_no_contacts.pt"
    motion_lib.save_to_file(pt_path)
    return str(pt_path)


def make_soma23_standing_motion_pt_with_nan_lrs(
    tmp_path, num_frames: int = 5, fps: float = 30.0
) -> str:
    """Finite gts/grs/dps but lrs contains NaN -- consumed path must fail finiteness."""
    from protomotions.components.motion_lib import MotionLib

    from knockout.eval.harness import soma23_robot_config

    kinematic_info = soma23_robot_config().kinematic_info
    num_bodies = kinematic_info.num_bodies
    num_dofs = kinematic_info.num_dofs

    motion_lib = MotionLib.empty(device="cpu")
    motion_lib.gts = torch.zeros(num_frames, num_bodies, 3)
    motion_lib.gts[:, :, 2] = 0.95
    motion_lib.grs = torch.zeros(num_frames, num_bodies, 4)
    motion_lib.grs[:, :, 3] = 1.0
    motion_lib.gvs = torch.zeros(num_frames, num_bodies, 3)
    motion_lib.gavs = torch.zeros(num_frames, num_bodies, 3)
    motion_lib.dps = torch.zeros(num_frames, num_dofs)
    motion_lib.dvs = torch.zeros(num_frames, num_dofs)
    motion_lib.lrs = torch.zeros(num_frames, num_bodies, 4)
    motion_lib.lrs[:, :, 3] = 1.0
    motion_lib.lrs[2, 0, 0] = float("nan")

    contacts = torch.zeros(num_frames, num_bodies)
    foot_names = ["LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"]
    foot_indices = [kinematic_info.body_names.index(name) for name in foot_names]
    contacts[:, foot_indices] = 1.0
    motion_lib.contacts = contacts

    motion_lib.length_starts = torch.tensor([0], dtype=torch.long)
    motion_lib.motion_num_frames = torch.tensor([num_frames], dtype=torch.long)
    motion_lib.motion_dt = torch.tensor([1.0 / fps])
    motion_lib.motion_lengths = torch.tensor([(num_frames - 1) / fps])
    motion_lib.motion_weights = torch.tensor([1.0])
    motion_lib.motion_files = ("synthetic_nan_lrs",)

    pt_path = tmp_path / "nan_lrs_motion.pt"
    motion_lib.save_to_file(pt_path)
    return str(pt_path)


def make_soma23_two_motion_pt(tmp_path, num_frames: int = 5, fps: float = 30.0) -> str:
    """Builds a 2-motion MotionLib .pt: motion 0 is the standing pose (see
    make_soma23_standing_motion_pt); motion 1 has a progressively stretched
    limb, so a test can assert the suite validates the SELECTED motion
    index's own frames, not motion 0's or the whole concatenated file's."""
    import torch as _torch
    from protomotions.components.motion_lib import MotionLib

    from knockout.eval.harness import soma23_robot_config

    kinematic_info = soma23_robot_config().kinematic_info
    num_bodies = kinematic_info.num_bodies
    num_dofs = kinematic_info.num_dofs
    total_frames = num_frames * 2

    motion_lib = MotionLib.empty(device="cpu")
    motion_lib.gts = _torch.zeros(total_frames, num_bodies, 3)
    motion_lib.gts[:, :, 2] = 0.95
    stretch = _torch.linspace(0.0, 0.5, num_frames)
    motion_lib.gts[num_frames:, 5, 2] += stretch  # motion 1 only: progressively stretch a limb
    motion_lib.grs = _torch.zeros(total_frames, num_bodies, 4)
    motion_lib.grs[:, :, 3] = 1.0
    motion_lib.gvs = _torch.zeros(total_frames, num_bodies, 3)
    motion_lib.gavs = _torch.zeros(total_frames, num_bodies, 3)
    motion_lib.dps = _torch.zeros(total_frames, num_dofs)
    motion_lib.dvs = _torch.zeros(total_frames, num_dofs)

    contacts = _torch.zeros(total_frames, num_bodies)
    foot_names = ["LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"]
    foot_indices = [kinematic_info.body_names.index(name) for name in foot_names]
    contacts[:, foot_indices] = 1.0
    motion_lib.contacts = contacts

    motion_lib.length_starts = _torch.tensor([0, num_frames], dtype=_torch.long)
    motion_lib.motion_num_frames = _torch.tensor([num_frames, num_frames], dtype=_torch.long)
    motion_lib.motion_dt = _torch.tensor([1.0 / fps, 1.0 / fps])
    motion_lib.motion_lengths = _torch.tensor([(num_frames - 1) / fps, (num_frames - 1) / fps])
    motion_lib.motion_weights = _torch.tensor([1.0, 1.0])
    motion_lib.motion_files = ("motion_0_standing", "motion_1_stretched")

    pt_path = tmp_path / "two_motion.pt"
    motion_lib.save_to_file(pt_path)
    return str(pt_path)
