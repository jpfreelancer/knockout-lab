"""Backend integration smoke test -- the only test needing the real Genesis
sim in this task. Kept intentionally minimal; every other check is a pure
function tested without Genesis."""
import pytest

from knockout.eval.harness import GenesisEvalSession
from tests.eval.conftest import make_soma23_standing_motion_pt, make_soma23_two_motion_pt


def test_genesis_eval_session_builds_and_asserts_backend(tmp_path):
    motion_file = make_soma23_standing_motion_pt(tmp_path)
    session = GenesisEvalSession(motion_file=motion_file, allow_legacy_runtime=True)

    session.setup()

    try:
        assert session.kinematic_info.num_bodies == 23
        assert session.kinematic_info.num_dofs == 66
        assert session.dof_index[session.kinematic_info.dof_names[0]] == 0
    finally:
        session.close()


def test_replay_motion_returns_one_frame_per_motion_frame(tmp_path):
    motion_file = make_soma23_standing_motion_pt(tmp_path, num_frames=5)
    session = GenesisEvalSession(motion_file=motion_file, allow_legacy_runtime=True)
    session.setup()

    try:
        replay = session.replay_motion(motion_id=0)
    finally:
        session.close()

    assert replay.rigid_body_pos.shape == (5, 23, 3)
    assert replay.dof_pos.shape == (5, 66)
    assert replay.reference_dof_pos.shape == (5, 66)
    assert replay.reference_contacts is not None
    assert replay.reference_contacts.shape == (5, 23)


def test_replay_motion_times_are_monotonic_and_cover_each_frame(tmp_path):
    motion_file = make_soma23_standing_motion_pt(tmp_path, num_frames=8)
    session = GenesisEvalSession(motion_file=motion_file, motion_id=0, allow_legacy_runtime=True)
    session.setup()
    try:
        replay = session.replay_motion(motion_id=0)
    finally:
        session.close()

    times = replay.motion_times.detach().cpu()
    assert times.shape[0] == 8
    deltas = times[1:] - times[:-1]
    assert (deltas > 0).all(), f"non-monotonic or wrap in motion_times: {times.tolist()}"
    dt = float(times[1] - times[0])
    for i, t in enumerate(times.tolist()):
        assert abs(t - i * dt) < 1e-4, f"frame {i}: time {t} != {i * dt}"


def test_replay_motion_keeps_pinned_motion_id(tmp_path):
    motion_file = make_soma23_two_motion_pt(tmp_path, num_frames=6)
    session = GenesisEvalSession(motion_file=motion_file, motion_id=1, allow_legacy_runtime=True)
    session.setup()
    try:
        assert int(session.env.motion_manager.motion_ids[0].item()) == 1
        replay = session.replay_motion(motion_id=1)
        assert int(session.env.motion_manager.motion_ids[0].item()) == 1
    finally:
        session.close()
    assert replay.dof_pos.shape[0] == 6


def test_multi_motion_library_requires_motion_id(tmp_path):
    motion_file = make_soma23_two_motion_pt(tmp_path)
    session = GenesisEvalSession(motion_file=motion_file, motion_id=None, allow_legacy_runtime=True)
    with pytest.raises(ValueError, match="motion_id"):
        session.setup()
