"""Provenance is a content-bound sidecar (not an embedded MotionLib key) that
proves which source bytes were corrected, by which algo/gate version, with
which admission result."""
import json
import torch
from configs.robot.soma23 import soma23_robot_config
from knockout.motion.left_x_correction import correct_left_x_on_disk
from knockout.motion.provenance import (
    CorrectionProvenance, sha256_of_file, provenance_path_for,
    write_provenance, read_provenance,
)
from tests.eval.conftest import make_soma23_left_x_defect_motion_pt


def test_provenance_roundtrip_binds_digests(tmp_path):
    ki = soma23_robot_config().kinematic_info
    dof_names, body_names = list(ki.dof_names), list(ki.body_names)
    src = make_soma23_left_x_defect_motion_pt(tmp_path)
    dst = str(tmp_path / "c.pt")
    correct_left_x_on_disk(src, dst, dof_names, body_names)

    prov = CorrectionProvenance(
        source_digest=sha256_of_file(src),
        corrected_digest=sha256_of_file(dst),
        correction_algo="left_x_sign_v1",
        gate_version="clip_admission_v1",
        admission_passed=True,
    )
    write_provenance(dst, prov)
    loaded = read_provenance(dst)
    assert loaded == prov
    assert provenance_path_for(dst).exists()
    assert json.loads(provenance_path_for(dst).read_text())["corrected_digest"] == prov.corrected_digest


def test_missing_provenance_reads_none(tmp_path):
    src = make_soma23_left_x_defect_motion_pt(tmp_path)
    assert read_provenance(src) is None
