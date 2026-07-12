"""Batch tool: corrects on disk once, records physical admission AND stand
membership per clip, and defines the stand set as the intersection."""
import json
from pathlib import Path
import knockout.motion.correct_and_admit_lib as lib
from tests.eval.conftest import make_soma23_left_x_defect_motion_pt


def test_stand_set_is_intersection(tmp_path, monkeypatch):
    src = make_soma23_left_x_defect_motion_pt(tmp_path)

    def fake_admit(motion_file, motion_id, run_root, device, gate_version):
        return True

    def fake_membership(motion_file, motion_id, device, gate_version):
        return motion_id == 0

    monkeypatch.setattr(lib, "_physical_admission", fake_admit)
    monkeypatch.setattr(lib, "_stand_membership_for_clip", fake_membership)

    manifest = lib.build_stand_set(
        src, out_dir=tmp_path / "out", gate_version="clip_admission_v1", device="cpu",
    )
    assert manifest["0"]["in_stand_set"] is True
    m = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert m["0"]["physical_admission"] and m["0"]["stand_membership"]
