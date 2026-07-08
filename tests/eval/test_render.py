"""Round-trip + render integration test against the real Genesis backend and
the MuJoCo visual oracle."""
import os

from knockout.eval.harness import GenesisEvalSession
from knockout.eval.render import load_mujoco_oracle, render_front_and_side, round_trip_matches_genesis
from tests.eval.conftest import make_soma23_standing_motion_pt


def _soma23_mjcf_path(session: GenesisEvalSession) -> str:
    robot_cfg = session.env.robot_config
    return os.path.join(robot_cfg.asset.asset_root, robot_cfg.asset.asset_file_name)


def test_round_trip_matches_genesis():
    session = GenesisEvalSession(motion_file=None)
    session.setup()
    try:
        model, data = load_mujoco_oracle(_soma23_mjcf_path(session))
        result = round_trip_matches_genesis(session, model, data)
    finally:
        session.close()

    assert result.passed, result.evidence


def test_render_front_and_side_writes_two_mp4s(tmp_path):
    motion_file = make_soma23_standing_motion_pt(tmp_path, num_frames=3)
    session = GenesisEvalSession(motion_file=motion_file)
    session.setup()
    try:
        replay = session.replay_motion(motion_id=0)
        model, data = load_mujoco_oracle(_soma23_mjcf_path(session))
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
