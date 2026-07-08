"""Backend integration smoke test -- the only test needing the real Genesis
sim in this task. Kept intentionally minimal; every other check is a pure
function tested without Genesis."""
from knockout.eval.harness import GenesisEvalSession
from tests.eval.conftest import make_soma23_standing_motion_pt


def test_genesis_eval_session_builds_and_asserts_backend(tmp_path):
    motion_file = make_soma23_standing_motion_pt(tmp_path)
    session = GenesisEvalSession(motion_file=motion_file)

    session.setup()

    try:
        assert session.kinematic_info.num_bodies == 23
        assert session.kinematic_info.num_dofs == 66
        assert session.dof_index[session.kinematic_info.dof_names[0]] == 0
    finally:
        session.close()


def test_replay_motion_returns_one_frame_per_motion_frame(tmp_path):
    motion_file = make_soma23_standing_motion_pt(tmp_path, num_frames=5)
    session = GenesisEvalSession(motion_file=motion_file)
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
