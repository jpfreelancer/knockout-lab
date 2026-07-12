"""The shared factory enforces correction ownership + admission before any env
construction. Four rejections: (1) uncorrected + no legacy opt-in, (2)
corrected artifact routed to legacy runtime path, (3) provenance digest
mismatch, (4) admission not PASS."""
import pytest
import torch
from protomotions.components.motion_lib import MotionLib
from configs.robot.soma23 import soma23_robot_config
from knockout.motion.left_x_correction import correct_left_x_on_disk
from knockout.motion.provenance import (
    CorrectionProvenance, sha256_of_file, write_provenance,
)
from knockout.motion.factory import (
    load_training_motion_lib, CorrectionMode, MotionAdmissionError,
)
from tests.eval.conftest import make_soma23_left_x_defect_motion_pt

GATE = "clip_admission_v1"


def _corrected_with_provenance(tmp_path, admission_passed=True):
    ki = soma23_robot_config().kinematic_info
    dof_names, body_names = list(ki.dof_names), list(ki.body_names)
    src = make_soma23_left_x_defect_motion_pt(tmp_path)
    dst = str(tmp_path / "c.pt")
    correct_left_x_on_disk(src, dst, dof_names, body_names)
    write_provenance(dst, CorrectionProvenance(
        source_digest=sha256_of_file(src),
        corrected_digest=sha256_of_file(dst),
        correction_algo="left_x_sign_v1",
        gate_version=GATE,
        admission_passed=admission_passed,
    ))
    return dst, dof_names


def test_corrected_artifact_loads_without_runtime_adapter(tmp_path):
    dst, dof_names = _corrected_with_provenance(tmp_path)
    lib, mode = load_training_motion_lib(dst, dof_names, device="cpu", gate_version=GATE)
    assert mode is CorrectionMode.ON_DISK
    assert not getattr(lib, "_soma23_left_x_corrected", False)


def test_legacy_uncorrected_uses_runtime_adapter(tmp_path):
    src = make_soma23_left_x_defect_motion_pt(tmp_path)
    dof_names = list(soma23_robot_config().kinematic_info.dof_names)
    lib, mode = load_training_motion_lib(
        src, dof_names, device="cpu", gate_version=GATE, allow_legacy_runtime=True,
    )
    assert mode is CorrectionMode.RUNTIME_ADAPTER
    assert getattr(lib, "_soma23_left_x_corrected", False)


def test_uncorrected_without_optin_fails_closed(tmp_path):
    src = make_soma23_left_x_defect_motion_pt(tmp_path)
    dof_names = list(soma23_robot_config().kinematic_info.dof_names)
    with pytest.raises(MotionAdmissionError, match="no correction provenance"):
        load_training_motion_lib(src, dof_names, device="cpu", gate_version=GATE)


def test_corrected_artifact_rejected_on_legacy_path(tmp_path):
    dst, dof_names = _corrected_with_provenance(tmp_path)
    with pytest.raises(MotionAdmissionError, match="already corrected"):
        load_training_motion_lib(
            dst, dof_names, device="cpu", gate_version=GATE, allow_legacy_runtime=True,
        )


def test_digest_mismatch_fails_closed(tmp_path):
    dst, dof_names = _corrected_with_provenance(tmp_path)
    data = torch.load(dst, weights_only=False)
    data["dps"] = data["dps"] + 1.0
    torch.save(data, dst)
    with pytest.raises(MotionAdmissionError, match="digest"):
        load_training_motion_lib(dst, dof_names, device="cpu", gate_version=GATE)


def test_admission_not_passed_fails_closed(tmp_path):
    dst, dof_names = _corrected_with_provenance(tmp_path, admission_passed=False)
    with pytest.raises(MotionAdmissionError, match="admission"):
        load_training_motion_lib(dst, dof_names, device="cpu", gate_version=GATE)


def test_gate_version_mismatch_fails_closed(tmp_path):
    dst, dof_names = _corrected_with_provenance(tmp_path)
    with pytest.raises(MotionAdmissionError, match="gate version"):
        load_training_motion_lib(dst, dof_names, device="cpu", gate_version="other_gate_v2")
