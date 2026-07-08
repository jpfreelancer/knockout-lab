"""Genesis integration tests for the obs-faithfulness checks. Each check is a
wiring guard (large perturbation, not tuned values) driving the live sim, so
there's no static "corrupt fixture" to inject -- these assert PASS on the
real Genesis backend, and a future real wiring bug is what would flip them RED."""
from knockout.eval.checks.obs_faithfulness import (
    contact_buffer_is_common_ordered,
    dof_channel_order_matches_kinematic_info,
    post_reset_contact_nonzero,
    projected_gravity_reflects_forced_tilt,
    quaternion_converted_once,
)
from knockout.eval.harness import GenesisEvalSession


def _built_session() -> GenesisEvalSession:
    session = GenesisEvalSession(motion_file=None)
    session.setup()
    return session


def test_dof_channel_order_matches_kinematic_info():
    session = _built_session()
    try:
        result = dof_channel_order_matches_kinematic_info(session)
    finally:
        session.close()
    assert result.passed, result.evidence


def test_projected_gravity_reflects_forced_tilt():
    session = _built_session()
    try:
        result = projected_gravity_reflects_forced_tilt(session)
    finally:
        session.close()
    assert result.passed, result.evidence


def test_post_reset_contact_nonzero():
    session = _built_session()
    try:
        result = post_reset_contact_nonzero(session)
    finally:
        session.close()
    assert result.passed, result.evidence


def test_quaternion_converted_once():
    session = _built_session()
    try:
        result = quaternion_converted_once(session)
    finally:
        session.close()
    assert result.passed, result.evidence


def test_contact_buffer_is_common_ordered():
    session = _built_session()
    try:
        result = contact_buffer_is_common_ordered(session)
    finally:
        session.close()
    assert result.passed, result.evidence
