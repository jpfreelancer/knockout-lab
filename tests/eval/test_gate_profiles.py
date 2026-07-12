"""Gate thresholds live in a versioned, frozen profile the experiment SELECTS
but cannot mutate (prevents self-certification)."""
import dataclasses
import pytest
from knockout.eval.gate_profiles import GateProfile, get_profile, STAND_READINESS_V1


def test_profile_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        STAND_READINESS_V1.zero_action_lean_max_rad = 99.0


def test_get_profile_by_name():
    assert get_profile("stand_readiness_v1") is STAND_READINESS_V1


def test_unknown_profile_raises():
    with pytest.raises(KeyError):
        get_profile("does_not_exist")


def test_profile_declares_required_thresholds():
    p = STAND_READINESS_V1
    for field in ("gate_version", "zero_action_lean_max_rad", "explained_variance_min",
                  "short_probe_epochs", "tracking_offbaseline_gt_error_max"):
        assert hasattr(p, field)
