"""Versioned gate profiles. Thresholds are defined ONCE here; the experiment
module selects a profile by name and never mutates it. Changing a threshold =
new profile id + a recorded reason (a threshold retune to green the ladder is
forbidden -- see CLAUDE.md)."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass


@dataclass(frozen=True)
class GateProfile:
    gate_version: str
    explained_variance_min: float
    tracking_offbaseline_gt_error_max: float
    action_std_drift_max: float
    kl_max_per_dim: float


STAND_READINESS_V1 = GateProfile(
    gate_version="stand_readiness_v1",
    explained_variance_min=0.30,
    tracking_offbaseline_gt_error_max=0.45,
    action_std_drift_max=0.50,
    kl_max_per_dim=0.05,
)

# Thresholds inherited from stand — rig unchanged; separate id for provenance and
# future locomotion-only threshold changes without retro-affecting stand.
LOCOMOTION_READINESS_V1 = dataclasses.replace(
    STAND_READINESS_V1,
    gate_version="locomotion_readiness_v1",
)

_PROFILES = {
    STAND_READINESS_V1.gate_version: STAND_READINESS_V1,
    LOCOMOTION_READINESS_V1.gate_version: LOCOMOTION_READINESS_V1,
}


def get_profile(name: str) -> GateProfile:
    return _PROFILES[name]
