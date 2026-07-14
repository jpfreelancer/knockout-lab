"""Yaw / heading helpers for COMMON xyzw quaternions (single source of truth)."""
from __future__ import annotations

import torch
from protomotions.utils.rotations import quat_from_angle_axis


def yaw_from_quat_xyzw(root_rot_xyzw: torch.Tensor) -> torch.Tensor:
    """Yaw about world Z from xyzw quaternion (closed-form)."""
    x, y, z, w = root_rot_xyzw.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def yaw_quat_xyzw(root_rot_xyzw: torch.Tensor) -> torch.Tensor:
    """Upright quaternion with the same world-Z yaw as ``root_rot_xyzw``."""
    yaw = yaw_from_quat_xyzw(root_rot_xyzw)
    z_axis = torch.zeros(
        root_rot_xyzw.shape[0], 3, device=root_rot_xyzw.device, dtype=root_rot_xyzw.dtype
    )
    z_axis[:, 2] = 1.0
    return quat_from_angle_axis(yaw, z_axis, w_last=True)
