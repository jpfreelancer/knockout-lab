"""Packed MotionLib subsetting: slice per-motion spans, rebuild length_starts."""
import pytest
import torch
from protomotions.components.motion_lib import MotionLib, MotionLibConfig

from knockout.motion.subset_motion_lib import subset_motion_lib_file, subset_motion_lib_packed
from tests.eval.conftest import make_soma23_two_motion_pt


def test_subset_single_motion_keeps_selected_frames_only(tmp_path):
    src = make_soma23_two_motion_pt(tmp_path, num_frames=5)
    packed = torch.load(src, weights_only=False)
    subset = subset_motion_lib_packed(packed, [1])

    assert len(subset["motion_files"]) == 1
    assert subset["motion_files"][0] == "motion_1_stretched"
    assert subset["gts"].shape[0] == 5
    assert subset["length_starts"].tolist() == [0]
    assert float(subset["gts"][-1, 5, 2]) == pytest.approx(1.45)


def test_subset_two_motions_reindexes_length_starts(tmp_path):
    src = make_soma23_two_motion_pt(tmp_path, num_frames=4)
    dst = str(tmp_path / "both.pt")
    subset_motion_lib_file(src, [0, 1], dst)

    lib = MotionLib(config=MotionLibConfig(motion_file=dst), device="cpu")
    assert lib.num_motions() == 2
    assert lib.length_starts.tolist() == [0, 4]
    assert lib.motion_num_frames.tolist() == [4, 4]
    assert lib.gts.shape[0] == 8
