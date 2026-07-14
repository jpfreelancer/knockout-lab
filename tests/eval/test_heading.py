import math

import pytest
import torch
from protomotions.utils.rotations import quat_from_angle_axis, quat_mul, quat_rotate_inverse

from knockout.eval.heading import yaw_from_quat_xyzw, yaw_quat_xyzw


def test_yaw_from_identity_is_zero():
    q = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    assert float(yaw_from_quat_xyzw(q)[0]) == pytest.approx(0.0, abs=1e-6)


def test_yaw_quat_round_trip_90_deg():
    yaw = math.radians(90.0)
    q = quat_from_angle_axis(
        torch.tensor([yaw]), torch.tensor([[0.0, 0.0, 1.0]]), w_last=True
    )
    got = float(yaw_from_quat_xyzw(q)[0])
    assert got == pytest.approx(yaw, abs=1e-5)
    yq = yaw_quat_xyzw(q)
    g = torch.tensor([[0.0, 0.0, -1.0]])
    pg = quat_rotate_inverse(yq, g, w_last=True)
    assert float(pg[0, :2].norm()) < 1e-5


def test_yaw_strip_drops_pitch_roll_keeps_heading():
    yaw = math.radians(30.0)
    pitch = math.radians(20.0)
    q_yaw = quat_from_angle_axis(
        torch.tensor([yaw]), torch.tensor([[0.0, 0.0, 1.0]]), w_last=True
    )
    q_pitch = quat_from_angle_axis(
        torch.tensor([pitch]), torch.tensor([[0.0, 1.0, 0.0]]), w_last=True
    )
    leaned = quat_mul(q_yaw, q_pitch, w_last=True)
    stripped = yaw_quat_xyzw(leaned)
    assert float(yaw_from_quat_xyzw(stripped)[0]) == pytest.approx(yaw, abs=1e-4)
    g = torch.tensor([[0.0, 0.0, -1.0]])
    pg = quat_rotate_inverse(stripped, g, w_last=True)
    assert float(pg[0, :2].norm()) < 1e-4
