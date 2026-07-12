"""Round-trip + render integration test against the real Genesis backend and
the MuJoCo visual oracle."""
from knockout.eval.harness import GenesisEvalSession
from knockout.eval.render import (
    load_mujoco_oracle,
    mjcf_path_from_robot_config,
    render_front_and_side,
    round_trip_matches_genesis,
)
from tests.eval.conftest import make_soma23_standing_motion_pt


def test_round_trip_matches_genesis():
    session = GenesisEvalSession(motion_file=None)
    session.setup()
    try:
        model, data = load_mujoco_oracle(mjcf_path_from_robot_config(session.env.robot_config))
        result = round_trip_matches_genesis(session, model, data)
    finally:
        session.close()

    assert result.passed, result.evidence


def test_render_front_and_side_writes_two_mp4s(tmp_path):
    motion_file = make_soma23_standing_motion_pt(tmp_path, num_frames=3)
    session = GenesisEvalSession(motion_file=motion_file, allow_legacy_runtime=True)
    session.setup()
    try:
        replay = session.replay_motion(motion_id=0)
        model, data = load_mujoco_oracle(mjcf_path_from_robot_config(session.env.robot_config))
        outputs = render_front_and_side(
            model,
            data,
            replay.rigid_body_pos[:, 0, :],
            replay.rigid_body_rot[:, 0, :],
            replay.dof_pos,
            out_dir=tmp_path / "render",
        )
    finally:
        session.close()

    assert outputs["front"].exists()
    assert outputs["side"].exists()
