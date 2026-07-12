"""Versioned gate profiles. Thresholds are defined ONCE here; the experiment
module selects a profile by name and never mutates it. Changing a threshold =
new profile id + a recorded reason (a threshold retune to green the ladder is
forbidden -- see CLAUDE.md)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GateProfile:
    gate_version: str
    zero_action_lean_max_rad: float
    joint_clamp_tolerance_rad: float
    torque_saturation_max_fraction: float
    contact_noise_floor_max: float
    short_probe_epochs: int
    explained_variance_min: float
    tracking_offbaseline_gt_error_max: float
    action_std_drift_max: float
    kl_max_per_dim: float


STAND_READINESS_V1 = GateProfile(
    gate_version="stand_readiness_v1",
    zero_action_lean_max_rad=0.20,
    joint_clamp_tolerance_rad=1e-3,
    torque_saturation_max_fraction=0.05,
    contact_noise_floor_max=0.10,
    short_probe_epochs=150,
    explained_variance_min=0.30,
    tracking_offbaseline_gt_error_max=0.45,
    action_std_drift_max=0.50,
    kl_max_per_dim=0.05,
)

_PROFILES = {STAND_READINESS_V1.gate_version: STAND_READINESS_V1}


def get_profile(name: str) -> GateProfile:
    return _PROFILES[name]
