"""Stand membership is separate from physical admission: a planted, near-static
clip is a member; a locomotion clip (large root travel / high dof speed) is not."""
import torch
from configs.robot.soma23 import soma23_robot_config
from knockout.motion.stand_membership import stand_membership, StandMembership


def _clip(root_xy_travel_m, dof_speed, planted_fraction, num_frames=30):
    ki = soma23_robot_config().kinematic_info
    nb, nd = ki.num_bodies, ki.num_dofs
    body_names = list(ki.body_names)
    gts = torch.zeros(num_frames, nb, 3)
    gts[:, :, 2] = 0.95
    gts[:, 0, 0] = torch.linspace(0.0, root_xy_travel_m, num_frames)
    dps = torch.zeros(num_frames, nd)
    dps += torch.linspace(0.0, dof_speed, num_frames).unsqueeze(1)
    contacts = torch.zeros(num_frames, nb, dtype=torch.bool)
    planted = int(planted_fraction * num_frames)
    for foot in ("LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"):
        contacts[:planted, body_names.index(foot)] = True
    return gts, dps, contacts, body_names


def test_static_planted_clip_is_stand_member():
    gts, dps, contacts, names = _clip(0.02, 0.01, 1.0)
    m = stand_membership(gts, dps, contacts, names, dt=1 / 30)
    assert isinstance(m, StandMembership) and m.is_member, m


def test_locomotion_clip_is_not_stand_member():
    gts, dps, contacts, names = _clip(1.5, 2.0, 0.4)
    m = stand_membership(gts, dps, contacts, names, dt=1 / 30)
    assert not m.is_member, m
