"""Suite-level integration test: the standing-pose fixture must admit
cleanly, and a corrupted copy (stretched limb) must fail loud."""
import torch
from protomotions.components.motion_lib import MotionLib, MotionLibConfig

from knockout.eval.suites.clip_admission import SourceTopology, run_clip_admission
from tests.eval.conftest import make_soma23_standing_motion_pt


def test_clip_admission_fails_closed_without_contacts(tmp_path):
    from tests.eval.conftest import make_soma23_standing_motion_pt_no_contacts

    motion_file = make_soma23_standing_motion_pt_no_contacts(tmp_path)
    result, _ = run_clip_admission(
        motion_file=motion_file,
        source_topology=SourceTopology.SOMA_SUBSELECT,
        motion_id=0,
        run_root=tmp_path / "runs",
    )
    names = {c.name: c.passed for c in result.checks}
    assert "reference_contacts_present" in names
    assert names["reference_contacts_present"] is False
    assert result.passed is False
    assert "foot_slide_within_bound" not in names or names.get("reference_contacts_present") is False


def test_standing_pose_clip_admits_cleanly(tmp_path):
    motion_file = make_soma23_standing_motion_pt(tmp_path)

    result, replay = run_clip_admission(
        motion_file=motion_file,
        source_topology=SourceTopology.SOMA_SUBSELECT,
        skip_topology_checks=False,
        run_root=tmp_path / "runs",
    )

    assert result.passed, [c for c in result.checks if not c.passed]
    assert replay is not None


def test_stretched_limb_clip_fails_bone_length_check(tmp_path):
    """bone_length_invariant flags bone length CHANGING over time, not an
    absolute length -- on this fixture's static pose (every frame identical
    by construction) a uniform per-frame offset leaves every frame equally
    "stretched" and so equally constant, invisible to the check. The
    corruption must vary across frames to be detectable, matching a real
    per-frame retargeting drift."""
    motion_file = make_soma23_standing_motion_pt(tmp_path)
    motion_lib = MotionLib(config=MotionLibConfig(motion_file=motion_file), device="cpu")
    num_frames = motion_lib.gts.shape[0]
    # torch.linspace must be pinned to "cpu" explicitly: a prior test's
    # Genesis session leaves torch's default device set to "cuda" as a
    # side effect (confirmed empirically), which would otherwise silently
    # produce a cuda tensor here despite motion_lib itself being on cpu.
    stretch = torch.linspace(0.0, 0.5, num_frames, device="cpu")
    motion_lib.gts[:, 5, 2] += stretch  # progressively stretch an arbitrary limb
    corrupted_path = str(tmp_path / "stretched.pt")
    motion_lib.save_to_file(corrupted_path)

    result, _replay = run_clip_admission(
        motion_file=corrupted_path,
        source_topology=SourceTopology.SOMA_SUBSELECT,
        skip_topology_checks=False,
        run_root=tmp_path / "runs",
    )

    assert not result.passed
    failed_names = [c.name for c in result.checks if not c.passed]
    assert "bone_length_invariant" in failed_names


def test_skip_topology_checks_rejected_for_non_soma_source(tmp_path):
    motion_file = make_soma23_standing_motion_pt(tmp_path)

    try:
        run_clip_admission(
            motion_file=motion_file,
            source_topology=SourceTopology.NON_SOMA_RETARGETED,
            skip_topology_checks=True,
            run_root=tmp_path / "runs",
        )
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_standing_pose_clip_admission_includes_self_penetration_check(tmp_path):
    motion_file = make_soma23_standing_motion_pt(tmp_path)

    result, _replay = run_clip_admission(
        motion_file=motion_file,
        source_topology=SourceTopology.SOMA_SUBSELECT,
        skip_topology_checks=False,
        run_root=tmp_path / "runs",
    )

    check_names = [c.name for c in result.checks]
    assert "self_penetration_within_bound" in check_names
    assert result.passed, [c for c in result.checks if not c.passed]


def test_run_clip_admission_selects_requested_motion_index(tmp_path):
    from tests.eval.conftest import make_soma23_two_motion_pt

    motion_file = make_soma23_two_motion_pt(tmp_path)

    result_0, _replay_0 = run_clip_admission(
        motion_file=motion_file,
        source_topology=SourceTopology.SOMA_SUBSELECT,
        skip_topology_checks=False,
        run_root=tmp_path / "runs" / "motion_0",
        motion_id=0,
    )
    result_1, _replay_1 = run_clip_admission(
        motion_file=motion_file,
        source_topology=SourceTopology.SOMA_SUBSELECT,
        skip_topology_checks=False,
        run_root=tmp_path / "runs" / "motion_1",
        motion_id=1,
    )

    assert result_0.passed, [c for c in result_0.checks if not c.passed]
    assert not result_1.passed
    failed_names = [c.name for c in result_1.checks if not c.passed]
    assert "bone_length_invariant" in failed_names
