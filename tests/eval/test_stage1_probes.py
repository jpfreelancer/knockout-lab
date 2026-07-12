import math
import torch
from knockout.eval.gate_profiles import STAND_READINESS_V1 as P
from knockout.eval.checks.stage1_probes import (
    contact_noise_below_floor,
    finite_states_under_bounded_random,
    foot_geometry_plausible,
    joint_positions_within_clamp,
    torque_below_saturation,
    zero_action_lean_within_bound,
)


def test_zero_action_lean_pass_and_fail():
    steps = 250
    upright = torch.zeros(steps, 3)
    upright[:, 2] = -1.0
    ok = zero_action_lean_within_bound(upright, max_lean_rad=P.zero_action_lean_max_rad)
    assert ok.passed and ok.backend == "genesis" and "max_lean_rad" in ok.threshold

    tilted = torch.zeros(steps, 3)
    tilted[:, 0] = -1.0
    bad = zero_action_lean_within_bound(tilted, max_lean_rad=P.zero_action_lean_max_rad)
    assert not bad.passed


def test_finite_states_pass_and_fail():
    ok = finite_states_under_bounded_random(torch.zeros(10, 5))
    assert ok.passed
    bad = finite_states_under_bounded_random(torch.tensor([[float("nan"), 0.0]]))
    assert not bad.passed


def test_joint_clamp_pass_and_fail():
    lower = torch.tensor([[-1.0, -1.0]])
    upper = torch.tensor([[1.0, 1.0]])
    ok = joint_positions_within_clamp(torch.zeros(1, 2), lower, upper, P.joint_clamp_tolerance_rad)
    assert ok.passed
    bad = joint_positions_within_clamp(torch.tensor([[2.0, 0.0]]), lower, upper, P.joint_clamp_tolerance_rad)
    assert not bad.passed


def test_torque_saturation_pass_and_fail():
    effort = torch.tensor([[100.0, 100.0]])
    ok = torque_below_saturation(torch.tensor([[10.0, 20.0]]), effort, P.torque_saturation_max_fraction)
    assert ok.passed
    bad = torque_below_saturation(torch.tensor([[100.0, 100.0]]), effort, P.torque_saturation_max_fraction)
    assert not bad.passed


def test_contact_noise_pass_and_fail():
    contacts = torch.tensor([True, False, False, False])
    planted = torch.tensor([True, True, False, False])
    ok = contact_noise_below_floor(contacts, planted, P.contact_noise_floor_max)
    assert ok.passed
    bad = contact_noise_below_floor(torch.tensor([True, True, True, True]), planted, 0.0)
    assert not bad.passed


def test_foot_geometry_pass_and_fail():
    ok = foot_geometry_plausible(torch.tensor([-0.05, -0.04, -0.03, -0.02]))
    assert ok.passed
    bad = foot_geometry_plausible(torch.tensor([-0.5, -0.4, -0.3, -0.2]))
    assert not bad.passed
