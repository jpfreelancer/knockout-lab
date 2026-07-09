import sys

from tests.eval.conftest import make_soma23_standing_motion_pt
from tools.eval.admit_clips import main as admit_clips_main
from tools.eval.check_obs import main as check_obs_main


def test_admit_clips_cli_exits_zero_on_clean_clip(tmp_path, monkeypatch):
    motion_file = make_soma23_standing_motion_pt(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["admit_clips.py", "--motion-file", motion_file, "--source-topology", "soma_subselect"]
    )

    assert admit_clips_main() == 0


def test_check_obs_cli_exits_zero(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["check_obs.py"])

    assert check_obs_main() == 0


def test_admit_clips_cli_run_root_overrides_default_eval_dir(tmp_path, monkeypatch):
    motion_file = make_soma23_standing_motion_pt(tmp_path)
    run_root = tmp_path / "custom_run_root"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "admit_clips.py",
            "--motion-file",
            motion_file,
            "--source-topology",
            "soma_subselect",
            "--run-root",
            str(run_root),
        ],
    )

    assert admit_clips_main() == 0
    assert list(run_root.glob("clip_admission_*/result.json"))
    assert not (tmp_path / "runs" / "eval").exists()


def test_admit_clips_cli_render_dir_writes_two_mp4s(tmp_path, monkeypatch):
    motion_file = make_soma23_standing_motion_pt(tmp_path, num_frames=3)
    render_dir = tmp_path / "render"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "admit_clips.py",
            "--motion-file",
            motion_file,
            "--source-topology",
            "soma_subselect",
            "--render-dir",
            str(render_dir),
        ],
    )

    assert admit_clips_main() == 0
    assert (render_dir / "front.mp4").exists()
    assert (render_dir / "side.mp4").exists()
