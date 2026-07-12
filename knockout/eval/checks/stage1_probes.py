"""Stage-1 probe pure-function checks. Thresholds come from the gate profile."""
from __future__ import annotations

import math

import torch

from knockout.eval.result import CheckResult

_FOOT_BODIES = ("LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase")


def zero_action_lean_within_bound(
    projected_gravity: torch.Tensor, max_lean_rad: float,
) -> CheckResult:
    """Gate on horizontal projected-gravity magnitude over the zero-action window."""
    horizontal = projected_gravity[:, :2].norm(dim=-1)
    max_lean = float(horizontal.max())
    lean_rad = math.asin(min(1.0, max_lean))
    return CheckResult(
        name="zero_action_lean",
        passed=lean_rad <= max_lean_rad,
        backend="genesis",
        evidence={"max_lean_rad": lean_rad},
        threshold={"max_lean_rad": max_lean_rad},
    )


def finite_states_under_bounded_random(states: torch.Tensor) -> CheckResult:
    passed = bool(torch.isfinite(states).all())
    return CheckResult(
        name="finite_states_bounded_random",
        passed=passed,
        backend="genesis",
        evidence={"finite": passed},
        threshold={"require_finite": True},
    )


def joint_positions_within_clamp(
    dof_pos: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor, tolerance_rad: float,
) -> CheckResult:
    below = (lower - dof_pos).clamp(min=0).max()
    above = (dof_pos - upper).clamp(min=0).max()
    violation = float(max(below, above))
    return CheckResult(
        name="joint_clamp",
        passed=violation <= tolerance_rad,
        backend="genesis",
        evidence={"max_violation_rad": violation},
        threshold={"tolerance_rad": tolerance_rad},
    )


def torque_below_saturation(
    torques: torch.Tensor, effort_limits: torch.Tensor, max_fraction: float,
) -> CheckResult:
    saturated = (torques.abs() >= effort_limits * (1.0 - 1e-3)).float().mean()
    frac = float(saturated)
    return CheckResult(
        name="torque_saturation",
        passed=frac <= max_fraction,
        backend="genesis",
        evidence={"saturation_fraction": frac},
        threshold={"max_fraction": max_fraction},
    )


def contact_noise_below_floor(
    contacts: torch.Tensor, planted_mask: torch.Tensor, max_noise_fraction: float,
) -> CheckResult:
    noise = contacts & ~planted_mask
    frac = float(noise.float().mean()) if contacts.numel() else 0.0
    return CheckResult(
        name="contact_noise_floor",
        passed=frac <= max_noise_fraction,
        backend="genesis",
        evidence={"noise_fraction": frac},
        threshold={"max_noise_fraction": max_noise_fraction},
    )


def foot_geometry_plausible(
    foot_heights: torch.Tensor, min_height_m: float = -0.15, max_height_m: float = 0.05,
) -> CheckResult:
    lo = float(foot_heights.min())
    hi = float(foot_heights.max())
    passed = lo >= min_height_m and hi <= max_height_m
    return CheckResult(
        name="foot_geometry",
        passed=passed,
        backend="genesis",
        evidence={"min_z": lo, "max_z": hi},
        threshold={"min_height_m": min_height_m, "max_height_m": max_height_m},
    )
