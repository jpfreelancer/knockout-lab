"""GenesisEvalSession must not double-correct a corrected-on-disk artifact, and
must fail closed on uncorrected data unless legacy mode is explicitly enabled."""
import pytest
from knockout.motion.factory import MotionAdmissionError
from knockout.eval.harness import GenesisEvalSession
from tests.eval.conftest import make_soma23_left_x_defect_motion_pt

GATE = "clip_admission_v1"


def test_uncorrected_without_legacy_flag_fails_closed(tmp_path):
    src = make_soma23_left_x_defect_motion_pt(tmp_path)
    session = GenesisEvalSession(motion_file=src, gate_version=GATE)
    with pytest.raises(MotionAdmissionError):
        session.setup()
