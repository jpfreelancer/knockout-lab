"""Gate thresholds live in a versioned, frozen profile the experiment SELECTS
but cannot mutate (prevents self-certification)."""
import dataclasses
import pytest
from knockout.eval.gate_profiles import GateProfile, get_profile, STAND_READINESS_V1


def test_profile_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        STAND_READINESS_V1.explained_variance_min = 99.0


def test_get_profile_by_name():
    assert get_profile("stand_readiness_v1") is STAND_READINESS_V1


def test_unknown_profile_raises():
    with pytest.raises(KeyError):
        get_profile("does_not_exist")


def test_profile_declares_required_thresholds():
    p = STAND_READINESS_V1
    for field in ("gate_version", "explained_variance_min",
                  "tracking_offbaseline_gt_error_max", "action_std_drift_max",
                  "kl_max_per_dim"):
        assert hasattr(p, field)


def test_locomotion_profile_registered():
    from knockout.eval.gate_profiles import LOCOMOTION_READINESS_V1
    assert get_profile("locomotion_readiness_v1") is LOCOMOTION_READINESS_V1


def test_locomotion_profile_frozen():
    from knockout.eval.gate_profiles import LOCOMOTION_READINESS_V1
    with pytest.raises(dataclasses.FrozenInstanceError):
        LOCOMOTION_READINESS_V1.explained_variance_min = 1.0


def test_locomotion_profile_inherits_stand_thresholds():
    from knockout.eval.gate_profiles import LOCOMOTION_READINESS_V1, STAND_READINESS_V1
    assert LOCOMOTION_READINESS_V1.gate_version == "locomotion_readiness_v1"
    assert LOCOMOTION_READINESS_V1.explained_variance_min == STAND_READINESS_V1.explained_variance_min
    assert (
        LOCOMOTION_READINESS_V1.tracking_offbaseline_gt_error_max
        == STAND_READINESS_V1.tracking_offbaseline_gt_error_max
    )
    assert LOCOMOTION_READINESS_V1.action_std_drift_max == STAND_READINESS_V1.action_std_drift_max
    assert LOCOMOTION_READINESS_V1.kl_max_per_dim == STAND_READINESS_V1.kl_max_per_dim
