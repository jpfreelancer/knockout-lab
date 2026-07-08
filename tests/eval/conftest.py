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
