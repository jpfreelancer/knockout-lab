import torch

from knockout.eval.checks.clip_topology import left_right_sides_not_swapped

BODY_NAMES = [
    "Hips", "LeftShoulder", "RightShoulder", "LeftHand", "RightHand",
    "LeftLeg", "RightLeg", "LeftFoot", "RightFoot",
]
# All pairs hang directly off Hips (index 0) -- real KinematicInfo.local_pos
# is parent-relative, so this keeps the synthetic fixture's per-body offset
# equal to its true world-frame bind offset (a one-level chain), matching
# what _global_bind_pose_offsets reconstructs for a deeper real rig chain.
PARENT_INDICES = [-1, 0, 0, 0, 0, 0, 0, 0, 0]


def _bind_local_pos() -> torch.Tensor:
    """x>0 = anatomical left in this synthetic rig's bind pose."""
    local_pos = torch.zeros(len(BODY_NAMES), 3)
    local_pos[1] = torch.tensor([0.2, 0.0, 0.0])
    local_pos[2] = torch.tensor([-0.2, 0.0, 0.0])
    local_pos[3] = torch.tensor([0.3, 0.0, 0.0])
    local_pos[4] = torch.tensor([-0.3, 0.0, 0.0])
    local_pos[5] = torch.tensor([0.1, 0.0, 0.0])
    local_pos[6] = torch.tensor([-0.1, 0.0, 0.0])
    local_pos[7] = torch.tensor([0.1, 0.0, 0.0])
    local_pos[8] = torch.tensor([-0.1, 0.0, 0.0])
    return local_pos


def test_left_right_sides_not_swapped_passes_when_consistent():
    pos = torch.zeros(4, len(BODY_NAMES), 3)
    pos[:, 1, 0] = 0.2
    pos[:, 2, 0] = -0.2
    pos[:, 3, 0] = 0.3
    pos[:, 4, 0] = -0.3
    pos[:, 5, 0] = 0.1
    pos[:, 6, 0] = -0.1
    pos[:, 7, 0] = 0.1
    pos[:, 8, 0] = -0.1

    result = left_right_sides_not_swapped(pos, BODY_NAMES, _bind_local_pos(), PARENT_INDICES)

    assert result.passed


def test_left_right_sides_not_swapped_fails_when_hands_are_mirrored():
    pos = torch.zeros(4, len(BODY_NAMES), 3)
    pos[:, 1, 0] = 0.2
    pos[:, 2, 0] = -0.2
    pos[:, 3, 0] = -0.3  # LeftHand data is systematically on the anatomical-right side
    pos[:, 4, 0] = 0.3   # RightHand data is systematically on the anatomical-left side
    pos[:, 5, 0] = 0.1
    pos[:, 6, 0] = -0.1
    pos[:, 7, 0] = 0.1
    pos[:, 8, 0] = -0.1

    result = left_right_sides_not_swapped(pos, BODY_NAMES, _bind_local_pos(), PARENT_INDICES)

    assert not result.passed
    assert "LeftHand/RightHand" in result.evidence["mismatched_pairs"]
