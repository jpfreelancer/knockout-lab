# Clip-Admission Gate Recalibration Implementation Plan

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the clip-admission gate (`knockout/eval/suites/clip_admission.py`) trustworthy — fix the four named suite-calibration bugs the SOMA-stack spike surfaced, validate against a human-eyeballed known-good clip, complete Gate 1c (raw BONES-SEED BVH provenance), and promote admission from advisory to a blocking gate on all downstream training — per `docs/superpowers/specs/2026-07-09-soma-stack-training-pipeline-design.md` §5.

**Architecture:** Four single-variable correctness fixes to existing pure check functions (`knockout/eval/checks/clip_topology.py`, `clip_kinematics.py`, `body_geometry.py`), each verified first by a synthetic unit test that reproduces the exact diagnosed bug mechanism (no Genesis needed), then wired into the suite (`knockout/eval/suites/clip_admission.py`). A small suite extension (`motion_id` selection) and a new thin render CLI (`tools/eval/render_motion.py`) let a human pick a calibration clip out of the shipped 61-motion BONES-SEED mini corpus. The suite is then re-run end-to-end on Genesis against that clip and against the original failing clip to confirm the fixes for real, Gate 1c is completed against a real HuggingFace-gated BVH download, and the recalibration is recorded in a findings doc mirroring the spike's own.

**Tech Stack:** Python 3.10, PyTorch, vendored ProtoMotions (`third_party/ProtoMotions`, pin `d85bc21`, pristine — zero edits), Genesis (`genesis-world==1.0.0`) as the real backend, MuJoCo (`mujoco>=3.0`) as the render-only FK oracle, `pytest`.

---

## Before you start

- Activate the environment: `source .venv_wsl/bin/activate` (sets `LD_LIBRARY_PATH` for Genesis's CUDA libs per the WSL2 gotcha in `CLAUDE.md`).
- Tasks 1–4 are pure-tensor unit tests — no GPU/Genesis needed, `protomotions` just needs to be importable (already `pip install -e`'d). Tasks 5–7 build/replay a real Genesis `BaseEnv` and need the venv active with a working GPU.
- Run the full fast suite at any point with `python -m pytest tests/eval -v`. Confirm the starting baseline before touching anything:

```bash
python -m pytest tests/eval -v
```

Expected: all existing tests pass (this is the pre-recalibration baseline — record the count, you'll compare against it after each task).

- **Never edit anything under `third_party/ProtoMotions/`.** Every fix below reuses existing vendored ProtoMotions utilities (FK helpers, rotation utilities) rather than re-deriving rotation math by hand.
- Per `CLAUDE.md` rule 4 and the design doc §5.2: **no threshold is loosened to force a pass.** Every fix below changes what quantity a check measures (a correctness fix), never the pass/fail bound on an unchanged, correct quantity.

---

### Task 1: Fix `left_right_sides_not_swapped` — heading-relative frame

**Bug (training-pipeline-design.md §5.1 bucket 1):** the check compares a bind-pose lateral-offset sign against a **world-frame** time-average on a fixed axis (`lateral_axis=0`, world X). A yawed/walking character's left-right separation rotates into a different world axis as it turns, so the comparison silently degrades or inverts — confirmed on the shipped mini clip, where two independent clips reported the byte-identical four "mismatched" pairs, which is statistically impossible if the clips were genuinely swapped. Fix: undo the root's yaw before comparing, so the comparison happens in the character's own heading-relative frame (matching the bind pose, which is itself defined at yaw=0).

**Files:**
- Modify: `knockout/eval/checks/clip_topology.py`
- Modify: `knockout/eval/suites/clip_admission.py`
- Test: `tests/eval/test_clip_topology.py`

- [ ] **Step 1: Write the failing tests**

Add a `root_rot` argument to the two existing tests (identity quaternion — no yaw, so behavior must stay unchanged), and add a new test reproducing the exact bug: a 90°-yawed character whose *local* left/right offsets are unchanged from the passing bind-pose fixture, which the old world-frame-only logic would flag as mismatched on every pair.

```python
# tests/eval/test_clip_topology.py
import math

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


def _identity_root_rot(num_frames: int) -> torch.Tensor:
    root_rot = torch.zeros(num_frames, 4)
    root_rot[:, 3] = 1.0
    return root_rot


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

    result = left_right_sides_not_swapped(
        pos, _identity_root_rot(4), BODY_NAMES, _bind_local_pos(), PARENT_INDICES
    )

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

    result = left_right_sides_not_swapped(
        pos, _identity_root_rot(4), BODY_NAMES, _bind_local_pos(), PARENT_INDICES
    )

    assert not result.passed
    assert "LeftHand/RightHand" in result.evidence["mismatched_pairs"]


def test_left_right_sides_not_swapped_passes_under_sustained_yaw_using_heading_relative_frame():
    """The exact bug from training-pipeline-design.md Sec 5.1 bucket 1: a
    fixed WORLD-frame lateral axis is blind to a yawed/walking character,
    whose left-right separation rotates into a different world axis. Root
    yawed 90 degrees; every body's LOCAL (heading-relative) offset is
    unchanged from the passing bind-pose fixture above -- the old
    world-frame-only comparison would report every pair mismatched (world
    X becomes degenerate: rotating a +-x-only local offset by 90 degrees
    puts the entire left/right separation on world Y, leaving both sides at
    an identical world-X value)."""
    yaw = math.pi / 2
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    local = _bind_local_pos()
    num_frames = 4
    pos = torch.zeros(num_frames, len(BODY_NAMES), 3)
    for i in range(1, len(BODY_NAMES)):
        x, y = local[i, 0].item(), local[i, 1].item()
        pos[:, i, 0] = x * cos_y - y * sin_y
        pos[:, i, 1] = x * sin_y + y * cos_y

    root_rot = torch.zeros(num_frames, 4)
    root_rot[:, 2] = math.sin(yaw / 2)
    root_rot[:, 3] = math.cos(yaw / 2)

    result = left_right_sides_not_swapped(pos, root_rot, BODY_NAMES, local, PARENT_INDICES)

    assert result.passed, result.evidence
```

- [ ] **Step 2: Run and verify the new test fails, existing tests fail on signature**

```bash
python -m pytest tests/eval/test_clip_topology.py -v
```

Expected: `TypeError: left_right_sides_not_swapped() takes ... positional arguments but ... were given` (the two existing tests now pass an extra `root_rot` arg the current function doesn't accept) and the new test errors the same way.

- [ ] **Step 3: Implement the heading-relative fix**

```python
# knockout/eval/checks/clip_topology.py
"""Reflection / handedness / limb-inversion checks -- default ON for any clip
source; only skippable for a soma_subselect source already verified once
through the real Genesis pipeline (see suites/clip_admission.py)."""
from __future__ import annotations

import torch

from knockout.eval.result import CheckResult

LEFT_RIGHT_BODY_PAIRS = [
    ("LeftShoulder", "RightShoulder"),
    ("LeftHand", "RightHand"),
    ("LeftLeg", "RightLeg"),
    ("LeftFoot", "RightFoot"),
]


def _global_bind_pose_offsets(local_pos: torch.Tensor, parent_indices: list[int]) -> torch.Tensor:
    """KinematicInfo.local_pos is PARENT-relative (the FK step is
    parent_global_pos + parent_global_rot @ local_pos[i], confirmed against
    pose_lib.py's FK implementation) -- it is near-zero for most distal
    bodies (e.g. LeftFoot relative to LeftShin carries no lateral offset;
    the real lateral separation lives on LeftLeg, higher up the chain).
    Comparing it directly against a world-frame position, as an earlier
    version of this check did, silently compares incommensurate frames and
    was confirmed wrong empirically on the real soma23 rig. At the bind
    pose (dof_pos == 0), every joint rotation is identity, so the true
    world-frame bind offset is exactly the cumulative sum of local_pos up
    each body's parent chain -- verified to match the independent
    fk_batch_mjcf_with_velocities oracle bit-for-bit. body_names/
    parent_indices are topologically ordered parent-before-child (soma23
    rig, confirmed), so a single forward pass suffices."""
    global_offsets = torch.zeros_like(local_pos)
    for body_idx, parent_idx in enumerate(parent_indices):
        if parent_idx == -1:
            global_offsets[body_idx] = local_pos[body_idx]
        else:
            global_offsets[body_idx] = global_offsets[parent_idx] + local_pos[body_idx]
    return global_offsets


def _extract_yaw(root_rot_xyzw: torch.Tensor) -> torch.Tensor:
    """Yaw (rotation about world Z) from an xyzw quaternion, via the
    standard closed-form quaternion-to-yaw formula -- independent of any
    per-body hinge decomposition. Only yaw is removed, not the full 3D
    orientation: "heading-relative" here means the character's facing
    direction, and this check's bind-pose comparison already assumes
    near-zero sustained pitch/roll (upright locomotion)."""
    x, y, z, w = root_rot_xyzw.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _heading_relative_xy(
    body_pos_xy: torch.Tensor, root_pos_xy: torch.Tensor, yaw: torch.Tensor
) -> torch.Tensor:
    """Rotates a body's world-XY offset from the root into the root's own
    facing frame by undoing yaw -- training-pipeline-design.md Sec 5.1
    bucket 1's fix: a yawed/walking character's left-right separation
    rotates into a different world axis every frame; comparing in this
    frame instead makes the comparison invariant to which way the
    character happens to be facing."""
    relative = body_pos_xy - root_pos_xy
    cos_yaw, sin_yaw = torch.cos(-yaw), torch.sin(-yaw)
    x = relative[..., 0] * cos_yaw - relative[..., 1] * sin_yaw
    y = relative[..., 0] * sin_yaw + relative[..., 1] * cos_yaw
    return torch.stack([x, y], dim=-1)


def left_right_sides_not_swapped(
    rigid_body_pos: torch.Tensor,
    root_rot: torch.Tensor,
    body_names: list[str],
    local_pos: torch.Tensor,
    parent_indices: list[int],
    root_body_index: int = 0,
    lateral_axis: int = 0,
) -> CheckResult:
    """Detects systematic left/right mirroring (the cross-skeleton retarget
    failure class). For each named pair, the bind-pose lateral-offset sign
    (reconstructed world-frame, see _global_bind_pose_offsets) must match
    the time-averaged HEADING-RELATIVE lateral-offset sign (root yaw
    removed, see _heading_relative_xy) -- comparing in a fixed world frame
    is blind to a yawed/walking character, whose separation rotates into a
    different world axis every frame. A momentary crossing (real motion,
    e.g. a cross-body punch) doesn't flip a time-average; a systematic
    swap does."""
    global_bind_pos = _global_bind_pose_offsets(local_pos, parent_indices)
    yaw = _extract_yaw(root_rot)
    root_pos_xy = rigid_body_pos[:, root_body_index, :2]
    mismatches: list[str] = []

    for left_name, right_name in LEFT_RIGHT_BODY_PAIRS:
        left_idx = body_names.index(left_name)
        right_idx = body_names.index(right_name)

        bind_left = global_bind_pos[left_idx, lateral_axis].item()
        bind_right = global_bind_pos[right_idx, lateral_axis].item()
        expected_left_greater = bind_left > bind_right

        left_heading_relative = _heading_relative_xy(rigid_body_pos[:, left_idx, :2], root_pos_xy, yaw)
        right_heading_relative = _heading_relative_xy(rigid_body_pos[:, right_idx, :2], root_pos_xy, yaw)
        observed_left = left_heading_relative[:, lateral_axis].mean().item()
        observed_right = right_heading_relative[:, lateral_axis].mean().item()
        observed_left_greater = observed_left > observed_right

        if expected_left_greater != observed_left_greater:
            mismatches.append(f"{left_name}/{right_name}")

    return CheckResult(
        name="left_right_sides_not_swapped",
        passed=len(mismatches) == 0,
        backend="none",
        evidence={"mismatched_pairs": mismatches},
        threshold={"lateral_axis": lateral_axis},
    )
```

- [ ] **Step 4: Run and verify all tests pass**

```bash
python -m pytest tests/eval/test_clip_topology.py -v
```

Expected: 4 passed.

- [ ] **Step 5: Wire `root_rot` into the suite**

In `knockout/eval/suites/clip_admission.py`, update the call site:

```python
        if source_topology == SourceTopology.NON_SOMA_RETARGETED or not skip_topology_checks:
            result.add(
                left_right_sides_not_swapped(
                    replay.rigid_body_pos,
                    replay.rigid_body_rot[:, 0, :],
                    kinematic_info.body_names,
                    kinematic_info.local_pos,
                    kinematic_info.parent_indices,
                )
            )
```

(only the added `replay.rigid_body_rot[:, 0, :]` line — root is body index 0 throughout this codebase, e.g. `clip_poses.py`'s `root_xy_within_foot_stance_hull` already hardcodes the same convention.)

- [ ] **Step 6: Run the full fast suite**

```bash
python -m pytest tests/eval -v
```

Expected: same pass count as the Task 1 baseline plus the 2 new tests (the suite-integration tests use the synthetic standing-pose fixture, which has zero yaw throughout, so they're unaffected by this fix).

- [ ] **Step 7: Commit**

```bash
git add knockout/eval/checks/clip_topology.py knockout/eval/suites/clip_admission.py tests/eval/test_clip_topology.py
git commit -m "$(cat <<'EOF'
fix(eval): compare left/right handedness in a heading-relative frame

left_right_sides_not_swapped compared a bind-pose lateral offset against
a fixed WORLD-frame axis, which is blind to a yawed/walking character
(its true separation rotates into a different world axis every frame) --
confirmed on the SOMA-stack spike, where two independent clips reported
the byte-identical four "mismatched" pairs. Root yaw is now removed
before comparing, matching the bind pose's own yaw=0 frame.
EOF
)"
```

---

### Task 2: Fix the contact-label heuristic robustness (`foot_slide` / `stance_hull` / `foot_up_axis`)

**Bug (training-pipeline-design.md §5.1 bucket 1):** `foot_slide_within_bound`, `root_xy_within_foot_stance_hull`, and `foot_up_axis_near_vertical` all trust the converter's raw ground-contact label unconditionally. A reported foot-slide of 5.7 m/frame at 30fps is 171 m/s — not a sliding planted foot but a **swing foot mislabeled as planted**. This is one bug, not three: fix it once, at the point where all three checks consume the label.

**Files:**
- Modify: `knockout/eval/checks/clip_kinematics.py`
- Modify: `knockout/eval/suites/clip_admission.py`
- Test: `tests/eval/test_clip_kinematics.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/eval/test_clip_kinematics.py -- add these two tests
def test_robust_planted_mask_drops_implausible_swing_foot_labels():
    from knockout.eval.checks.clip_kinematics import robust_planted_mask

    # 3 frames, 1 body labeled planted throughout, but it jumps 2m between
    # frames 0->1 -- far beyond any physically-plausible planted-foot speed
    # (a real mislabeled swing foot on the shipped BONES-SEED mini clip
    # measured 5.7 m/frame at 30fps, i.e. 171 m/s).
    pos = torch.zeros(3, 1, 3)
    pos[1, 0, 0] = 2.0
    pos[2, 0, 0] = 2.0
    contacts = torch.ones(3, 1)

    mask = robust_planted_mask(pos, contacts, foot_body_indices=[0], max_displacement_m_per_frame=0.5)

    assert not mask[0, 0]
    assert not mask[1, 0]
    assert mask[2, 0]  # frame 1->2 has zero displacement -- stays planted


def test_robust_planted_mask_keeps_genuinely_planted_labels():
    from knockout.eval.checks.clip_kinematics import robust_planted_mask

    pos = torch.zeros(3, 1, 3)  # static, in contact throughout
    contacts = torch.ones(3, 1)

    mask = robust_planted_mask(pos, contacts, foot_body_indices=[0], max_displacement_m_per_frame=0.5)

    assert mask.all()
```

- [ ] **Step 2: Run and verify it fails**

```bash
python -m pytest tests/eval/test_clip_kinematics.py -v -k robust_planted_mask
```

Expected: `ImportError: cannot import name 'robust_planted_mask'`.

- [ ] **Step 3: Implement `robust_planted_mask`**

Add to `knockout/eval/checks/clip_kinematics.py` (after the imports, before `finite_motion_data`):

```python
MAX_PLAUSIBLE_PLANTED_DISPLACEMENT_M_PER_FRAME = 0.5
"""A planted-foot label this implausible is a swing-foot mislabel, not a
real slide: ~17x foot_slide_within_bound's own 0.03 m/frame violation
tolerance (so this never masks a genuine slide violation) and ~11x
smaller than the 5.7 m/frame swing-foot artifact actually observed on the
shipped BONES-SEED mini clip (171 m/s -- physically impossible for a foot
in contact). Assumes the BONES-SEED converter's fixed 30fps
motion_for_trackers output convention (deep-dive-bones-seed.md Sec 3)."""


def robust_planted_mask(
    rigid_body_pos: torch.Tensor,
    reference_contacts: torch.Tensor,
    foot_body_indices: list[int],
    max_displacement_m_per_frame: float = MAX_PLAUSIBLE_PLANTED_DISPLACEMENT_M_PER_FRAME,
) -> torch.Tensor:
    """Cross-validates the converter's raw ground-contact label against
    kinematic evidence before any downstream check trusts a frame as
    "planted": a frame keeps its raw label only if the body's own
    frame-to-frame speed is ALSO physically plausible for a planted foot.
    One shared home for foot_slide_within_bound, root_xy_within_foot_stance_hull,
    and foot_up_axis_near_vertical -- training-pipeline-design.md Sec 5.1's
    finding was that a single mislabeled swing foot cascades into all
    three as one bug, not three."""
    robust = reference_contacts.clone() > 0.5
    for body_idx in foot_body_indices:
        positions_xy = rigid_body_pos[:, body_idx, :2]
        frame_to_frame = (positions_xy[1:] - positions_xy[:-1]).norm(dim=-1)
        implausible = frame_to_frame > max_displacement_m_per_frame
        # Either endpoint of an over-fast transition could be the mislabel;
        # drop both rather than guess which one is correct.
        robust[1:, body_idx] &= ~implausible
        robust[:-1, body_idx] &= ~implausible
    return robust.float()
```

- [ ] **Step 4: Run and verify it passes**

```bash
python -m pytest tests/eval/test_clip_kinematics.py -v -k robust_planted_mask
```

Expected: 2 passed.

- [ ] **Step 5: Wire it into the suite**

In `knockout/eval/suites/clip_admission.py`, add the import and replace the three call sites:

```python
from knockout.eval.checks.clip_kinematics import (
    bone_length_invariant,
    finite_motion_data,
    foot_slide_within_bound,
    load_fidelity_to_reference,
    robust_planted_mask,
    self_penetration_within_bound,
)
```

```python
        if replay.reference_contacts is not None:
            robust_contacts = robust_planted_mask(
                replay.rigid_body_pos, replay.reference_contacts, foot_body_indices
            )
            result.add(foot_slide_within_bound(replay.rigid_body_pos, robust_contacts, foot_body_indices))
            result.add(
                root_xy_within_foot_stance_hull(replay.rigid_body_pos, robust_contacts, foot_body_indices)
            )
            result.add(
                foot_up_axis_near_vertical(replay.rigid_body_rot, robust_contacts, foot_body_indices)
            )
```

The three check functions themselves (`clip_poses.py`, `clip_kinematics.py`) are unchanged — only what tensor the suite passes them as "contacts" changes, matching the design doc's own framing: "make the checks' use of it robust."

- [ ] **Step 6: Run the full fast suite**

```bash
python -m pytest tests/eval -v
```

Expected: same pass count as before plus the 2 new tests.

- [ ] **Step 7: Commit**

```bash
git add knockout/eval/checks/clip_kinematics.py knockout/eval/suites/clip_admission.py tests/eval/test_clip_kinematics.py
git commit -m "$(cat <<'EOF'
fix(eval): cross-validate ground-contact labels before trusting them as planted

foot_slide_within_bound, root_xy_within_foot_stance_hull, and
foot_up_axis_near_vertical all trusted the converter's raw contact label
unconditionally -- a swing foot mislabeled as planted (observed: 5.7
m/frame at 30fps = 171 m/s) cascaded into all three as false rejections.
robust_planted_mask now ANDs the label with a physically-plausible-speed
gate, shared by all three checks (one bug, one fix).
EOF
)"
```

---

### Task 3: Fix `self_penetration_within_bound` — box radius geometric mean

**Bug (training-pipeline-design.md §5.1 bucket 1):** feet (and other box geoms) are approximated by their **largest half-extent** as an isotropic sphere radius. soma23's foot box is `size="0.075 0.045 0.028"` (length/width/height half-extents) — using the 0.075 length half-extent as a sphere radius in every direction overstates the box's true cross-section in its narrower directions, so a feet-together idle at a normal stance width self-overlaps at the sphere level while the real (non-spherical) boxes never touch. Fix: use the geometric mean of the three half-extents, which is far less biased by the box's longest axis.

**Files:**
- Modify: `knockout/eval/body_geometry.py`
- Test: `tests/eval/test_body_geometry.py`, `tests/eval/test_clip_kinematics.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/eval/test_body_geometry.py
"""body_geometry reads the soma23 MJCF directly -- confirmed values below are
taken from a live read of third_party/ProtoMotions/protomotions/data/assets/mjcf/soma23_humanoid.xml,
not hand-guessed, so a future MJCF edit that changes these will fail this test loudly."""
from knockout.eval.body_geometry import body_bounding_radii, self_collision_exclusion_pairs
from knockout.eval.harness import mjcf_path_from_robot_config, soma23_robot_config


def _mjcf_path() -> str:
    return mjcf_path_from_robot_config(soma23_robot_config())


def test_body_bounding_radii_covers_every_body_with_a_geom():
    radii = body_bounding_radii(_mjcf_path())

    assert radii["Hips"] == 0.08  # sphere, size=[0.08]
    assert radii["Neck1"] == 0.04  # capsule, size=[0.04]
    # box, size=[0.075, 0.075, 0.105] -> geometric mean of the 3 half-extents
    assert abs(radii["Head"] - 0.0839) < 1e-3
    assert len(radii) == 23


def test_body_bounding_radii_box_geoms_use_geometric_mean_not_largest_extent():
    """training-pipeline-design.md Sec 5.1 bucket 1: RightFoot's box is
    size=[0.075, 0.045, 0.028] -- the largest half-extent (0.075) is almost
    2x the geometric mean (~0.0455), and using the largest half-extent as
    an isotropic sphere radius is exactly what caused the false
    self-penetration on a normal feet-together stance."""
    radii = body_bounding_radii(_mjcf_path())

    assert abs(radii["RightFoot"] - 0.04555) < 1e-3
    assert radii["RightFoot"] < 0.075


def test_self_collision_exclusion_pairs_matches_mjcf_contact_block():
    pairs = self_collision_exclusion_pairs(_mjcf_path())

    assert frozenset(("Hips", "Spine2")) in pairs
    assert frozenset(("RightArm", "Chest")) in pairs
    assert frozenset(("LeftArm", "Spine2")) in pairs
    assert len(pairs) == 12
```

```python
# tests/eval/test_clip_kinematics.py -- add this test
def test_self_penetration_passes_for_realistic_foot_stance_with_tightened_box_radius():
    """Reproduces the exact false-positive from training-pipeline-design.md
    Sec 5.1 bucket 1 using soma23's real foot box half-extents
    (size=[0.075, 0.045, 0.028]): at a normal 0.10m feet-together stance
    separation, the OLD largest-half-extent radius (0.075 each) computes
    bound = 0.8*(0.075+0.075) = 0.12 > 0.10 -- a false self-penetration.
    The tightened geometric-mean radius (~0.0455 each) computes
    bound = 0.8*(0.0455+0.0455) = 0.0728 < 0.10 -- correctly passes."""
    from knockout.eval.checks.clip_kinematics import self_penetration_within_bound

    rigid_body_pos = torch.tensor([[[0.0, 0.0, 0.0], [0.10, 0.0, 0.0]]])
    body_names = ["RightFoot", "LeftFoot"]
    parent_indices = [-1, -1]
    tightened_radii = {"RightFoot": 0.04555, "LeftFoot": 0.04555}

    result = self_penetration_within_bound(
        rigid_body_pos, body_names, parent_indices, tightened_radii, mjcf_exclude_pairs=set()
    )

    assert result.passed, result.evidence
```

- [ ] **Step 2: Run and verify these fail**

```bash
python -m pytest tests/eval/test_body_geometry.py tests/eval/test_clip_kinematics.py -v -k "geometric_mean or realistic_foot_stance or bounding_radii_covers"
```

Expected: `test_body_bounding_radii_covers_every_body_with_a_geom` fails (Head assertion still expects the old 0.105 max-half-extent value), `test_body_bounding_radii_box_geoms_use_geometric_mean_not_largest_extent` fails (`radii["RightFoot"] == 0.075` currently), `test_self_penetration_passes_for_realistic_foot_stance_with_tightened_box_radius` passes trivially already (it's a pure test of `self_penetration_within_bound`, not `body_bounding_radii` — included here for documentation of the mechanism, not as a red/green driver for this step).

- [ ] **Step 3: Implement the geometric-mean box radius**

```python
# knockout/eval/body_geometry.py
"""Self-collision geometry extracted directly from the soma23 MJCF -- body
bounding radii and the rig author's own <contact><exclude> pairs. Single
source of truth per CLAUDE.md: never hand-restate MJCF geometry."""
from __future__ import annotations

from dm_control import mjcf


def body_bounding_radii(mjcf_path: str) -> dict[str, float]:
    """One conservative bounding-sphere radius per body, from its <geom> size:
    sphere/capsule -> size[0] (the radius); box -> the GEOMETRIC MEAN of the
    3 half-extents. The geometric mean, not the largest half-extent, is used
    for boxes because an isotropic sphere sized by an elongated box's
    longest axis (e.g. soma23's foot: 0.075m length half-extent vs 0.045m
    width half-extent) overstates the box's true cross-section in its
    narrower directions -- confirmed to cause a false self-penetration
    between two feet placed side-by-side at a normal stance width, even
    though the real (non-spherical) boxes never touch
    (training-pipeline-design.md Sec 5.1 bucket 1)."""
    root = mjcf.from_path(mjcf_path)
    radii: dict[str, float] = {}
    for body in root.find_all("body"):
        if not body.geom:
            continue
        geom = body.geom[0]
        if geom.type == "box":
            half_extents = [float(s) for s in geom.size]
            radii[body.name] = (half_extents[0] * half_extents[1] * half_extents[2]) ** (1 / 3)
        else:
            radii[body.name] = float(geom.size[0])
    return radii


def self_collision_exclusion_pairs(mjcf_path: str) -> set[frozenset[str]]:
    """The MJCF's own <contact><exclude> list -- adjacent-body pairs the rig
    author already decided should never register self-collision (e.g.
    overlapping torso segments at the rest pose)."""
    root = mjcf.from_path(mjcf_path)
    pairs: set[frozenset[str]] = set()
    if root.contact is not None:
        for exclude in root.contact.exclude:
            pairs.add(frozenset((exclude.body1.name, exclude.body2.name)))
    return pairs
```

- [ ] **Step 4: Run and verify all pass**

```bash
python -m pytest tests/eval/test_body_geometry.py tests/eval/test_clip_kinematics.py -v
```

Expected: all passed.

- [ ] **Step 5: Run the full fast suite**

```bash
python -m pytest tests/eval -v
```

Expected: same pass count as before plus the 2 new tests (the standing-pose fixture used by `test_clip_admission_suite.py` already passes `self_penetration_within_bound` under the OLD radii too — a static feet-apart standing pose isn't close enough to trip either version — so this is a pure regression-safety check, not expected to newly flip anything there).

- [ ] **Step 6: Commit**

```bash
git add knockout/eval/body_geometry.py tests/eval/test_body_geometry.py tests/eval/test_clip_kinematics.py
git commit -m "$(cat <<'EOF'
fix(eval): use geometric-mean box radius for self-penetration, not largest extent

body_bounding_radii approximated every box geom's bounding sphere by its
LARGEST half-extent. For an elongated box (soma23's foot:
size=[0.075, 0.045, 0.028]) that overstates the box's cross-section in
its narrower directions, causing a false self-penetration between two
feet at a normal stance width even though the real boxes never touch.
The geometric mean of the 3 half-extents is far less biased by the box's
longest axis.
EOF
)"
```

---

### Task 4: Fix `load_fidelity_to_reference` — compare in orientation space, not raw DOF angles

**Bug (training-pipeline-design.md §5.1 bucket 2):** `load_fidelity_to_reference` failed with `max_error_rad: 2.36` on the shipped clip's `RightForeArm_z`/`LeftForeArm_z` DOFs but was *exactly* 0.0 on the Kimodo clip, proving the replay harness itself is faithful. soma23 approximates every ball joint with 3 orthogonal hinges (confirmed: every body in the MJCF has exactly 3 joints), and that 3-parameter decomposition is non-unique: `(roll, pitch, yaw)` and `(roll+π, π-pitch, yaw+π)` compose to the **identical** orientation under soma23's `Rx @ Ry @ Rz` per-body composition order (confirmed against `pose_lib.py`'s own `extract_qpos_from_transforms` `euler_xyz` decomposition and verified numerically below), but differ by ~π element-wise. A raw per-angle comparison flags that as a huge error for an identical pose. Fix: compound each body's 3 hinges into one orientation (reusing the exact, already-tested ProtoMotions FK helper that builds it during training/replay — never re-derived here) and compare via quaternion geodesic distance.

**Files:**
- Modify: `knockout/eval/checks/clip_kinematics.py`
- Modify: `knockout/eval/suites/clip_admission.py`
- Test: `tests/eval/test_clip_kinematics.py`

- [ ] **Step 1: Write the failing tests**

Add `import math` to the top of `tests/eval/test_clip_kinematics.py` (alongside the existing `import torch`), then replace the two existing `load_fidelity_to_reference` tests and add a third:

```python
def _single_ball_joint_hinge_axes_map() -> dict[int, torch.Tensor]:
    """One body (index 1) with 3 orthogonal hinges (x, y, z) -- soma23's
    actual per-body joint convention (every body in the MJCF has exactly 3
    hinges, confirmed by direct read of soma23_humanoid.xml)."""
    axes = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    return {1: axes}


def test_load_fidelity_to_reference_passes_within_tolerance():
    hinge_axes_map = _single_ball_joint_hinge_axes_map()
    replayed = torch.zeros(3, 3)
    reference = replayed + 1e-4

    result = load_fidelity_to_reference(replayed, reference, hinge_axes_map, tol=1e-2)

    assert result.passed


def test_load_fidelity_to_reference_fails_outside_tolerance():
    hinge_axes_map = _single_ball_joint_hinge_axes_map()
    replayed = torch.zeros(3, 3)
    reference = replayed.clone()
    reference[1, 0] = 0.5

    result = load_fidelity_to_reference(replayed, reference, hinge_axes_map, tol=1e-2)

    assert not result.passed


def test_load_fidelity_to_reference_passes_on_equivalent_hinge_triple_at_gimbal_boundary():
    """The exact bug from training-pipeline-design.md Sec 5.1 bucket 2:
    (roll, pitch, yaw) and (roll+pi, pi-pitch, yaw+pi) compose to the
    IDENTICAL rotation under soma23's Rx@Ry@Rz per-body 3-hinge convention
    (verified numerically against pose_lib.py's own composition order --
    see this plan's Task 4 preamble), but differ by ~pi element-wise. The
    OLD raw-angle comparison would report this as a huge error for an
    identical pose; the orientation-space comparison must not."""
    hinge_axes_map = _single_ball_joint_hinge_axes_map()
    roll, pitch, yaw = 0.4, 0.6, 0.3
    replayed = torch.tensor([[roll, pitch, yaw]])
    reference = torch.tensor([[roll + math.pi, math.pi - pitch, yaw + math.pi]])

    result = load_fidelity_to_reference(replayed, reference, hinge_axes_map, tol=1e-2)

    assert result.passed, result.evidence
    raw_diff = (replayed - reference).abs().max().item()
    assert raw_diff > 1.0  # documents that the old raw-angle comparison would have failed loudly
```

- [ ] **Step 2: Run and verify these fail**

```bash
python -m pytest tests/eval/test_clip_kinematics.py -v -k load_fidelity
```

Expected: `TypeError: load_fidelity_to_reference() missing 1 required positional argument: 'hinge_axes_map'` on all three.

- [ ] **Step 3: Implement the orientation-space comparison**

Replace `load_fidelity_to_reference` in `knockout/eval/checks/clip_kinematics.py`:

```python
def load_fidelity_to_reference(
    replayed_dof_pos: torch.Tensor,
    reference_dof_pos: torch.Tensor,
    hinge_axes_map: dict[int, torch.Tensor],
    tol: float = 1e-2,
) -> CheckResult:
    """Compares Genesis's replayed dof_pos against the commanded MotionLib
    reference in ORIENTATION space (per-ball-joint geodesic angle), not as
    a raw per-DOF-angle difference. soma23 approximates every ball joint
    with 3 orthogonal hinges, and that 3-parameter decomposition is
    non-unique -- the verified alternate-solution identity
    (roll+pi, pi-pitch, yaw+pi) [see pose_lib.py's own
    extract_qpos_from_transforms 'euler_xyz' branch and its documented
    Rx@Ry@Rz composition order] produces the IDENTICAL orientation from a
    hinge triple that looks nothing alike element-wise. A raw per-angle
    comparison flags that as a large error for an identical pose;
    comparing the compounded orientation -- via the same pristine
    ProtoMotions FK helper that builds it during training/replay, never
    re-derived here -- does not."""
    from protomotions.components.pose_lib import (
        extract_transforms_from_qpos_non_root_ignore_fixed_helper as compound_hinge_rotations,
    )
    from protomotions.utils.rotations import matrix_to_quaternion

    replayed_mats = compound_hinge_rotations(hinge_axes_map, replayed_dof_pos)
    reference_mats = compound_hinge_rotations(hinge_axes_map, reference_dof_pos)
    replayed_quat = matrix_to_quaternion(replayed_mats, w_last=True)
    reference_quat = matrix_to_quaternion(reference_mats, w_last=True)

    dot = (replayed_quat * reference_quat).sum(dim=-1).abs().clamp(-1.0, 1.0)
    geodesic_angle = 2.0 * torch.acos(dot)
    max_error = geodesic_angle.max().item()

    return CheckResult(
        name="load_fidelity_to_reference",
        passed=max_error < tol,
        backend="genesis",
        evidence={"max_error_rad": max_error, "mean_error_rad": geodesic_angle.mean().item()},
        threshold={"tol_rad": tol},
    )
```

- [ ] **Step 4: Run and verify all pass**

```bash
python -m pytest tests/eval/test_clip_kinematics.py -v -k load_fidelity
```

Expected: 3 passed.

- [ ] **Step 5: Wire `hinge_axes_map` into the suite**

In `knockout/eval/suites/clip_admission.py`:

```python
        result.add(
            load_fidelity_to_reference(replay.dof_pos, replay.reference_dof_pos, kinematic_info.hinge_axes_map)
        )
```

- [ ] **Step 6: Run the full fast suite**

```bash
python -m pytest tests/eval -v
```

Expected: same pass count as before plus the 1 new test (2 existing tests rewritten in place, 1 net new).

- [ ] **Step 7: Commit**

```bash
git add knockout/eval/checks/clip_kinematics.py knockout/eval/suites/clip_admission.py tests/eval/test_clip_kinematics.py
git commit -m "$(cat <<'EOF'
fix(eval): compare load fidelity in orientation space, not raw DOF angles

load_fidelity_to_reference diffed replayed vs reference dof_pos
element-wise, but soma23's 3-orthogonal-hinge ball-joint approximation
has a non-unique decomposition: (roll, pitch, yaw) and
(roll+pi, pi-pitch, yaw+pi) compose to the identical orientation but
differ by ~pi per-angle. Now compounds each body's 3 hinges into a
quaternion (reusing pose_lib.py's own pristine FK helper) and compares
via geodesic distance, which is invariant to this ambiguity.
EOF
)"
```

---

### Task 5: Suite support for selecting a motion index + a render CLI for eyeballing candidates

**Why:** §5.2 step 1 requires picking "a simple locomotion clip... eyeballed as correct by a human" as the calibration ground truth. The shipped BONES-SEED mini corpus (`soma23_bones_seed_mini.pt`) already packs 61 motions into one file, so the natural, lowest-friction source for that clip is one of those 61 — but `run_clip_admission` currently always replays (and finiteness/bone-length-checks) motion index 0 of whatever file it's given, and there is no way to look at a candidate clip before admission has even been calibrated against it (which is the whole point of this stage). Both gaps are fixed here.

**Files:**
- Modify: `knockout/eval/suites/clip_admission.py`
- Modify: `tools/eval/admit_clips.py`
- Create: `tools/eval/render_motion.py`
- Test: `tests/eval/test_clip_admission_suite.py`, `tests/eval/conftest.py`, `tests/eval/test_cli_tools.py`

- [ ] **Step 1: Write the failing test for motion-index selection**

Add a fixture building a 2-motion library to `tests/eval/conftest.py`:

```python
# tests/eval/conftest.py -- add this function
def make_soma23_two_motion_pt(tmp_path, num_frames: int = 5, fps: float = 30.0) -> str:
    """Builds a 2-motion MotionLib .pt: motion 0 is the standing pose (see
    make_soma23_standing_motion_pt); motion 1 has a progressively stretched
    limb, so a test can assert the suite validates the SELECTED motion
    index's own frames, not motion 0's or the whole concatenated file's."""
    import torch as _torch
    from protomotions.components.motion_lib import MotionLib

    from knockout.eval.harness import soma23_robot_config

    kinematic_info = soma23_robot_config().kinematic_info
    num_bodies = kinematic_info.num_bodies
    num_dofs = kinematic_info.num_dofs
    total_frames = num_frames * 2

    motion_lib = MotionLib.empty(device="cpu")
    motion_lib.gts = _torch.zeros(total_frames, num_bodies, 3)
    motion_lib.gts[:, :, 2] = 0.95
    stretch = _torch.linspace(0.0, 0.5, num_frames)
    motion_lib.gts[num_frames:, 5, 2] += stretch  # motion 1 only: progressively stretch a limb
    motion_lib.grs = _torch.zeros(total_frames, num_bodies, 4)
    motion_lib.grs[:, :, 3] = 1.0
    motion_lib.gvs = _torch.zeros(total_frames, num_bodies, 3)
    motion_lib.gavs = _torch.zeros(total_frames, num_bodies, 3)
    motion_lib.dps = _torch.zeros(total_frames, num_dofs)
    motion_lib.dvs = _torch.zeros(total_frames, num_dofs)

    contacts = _torch.zeros(total_frames, num_bodies)
    foot_names = ["LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"]
    foot_indices = [kinematic_info.body_names.index(name) for name in foot_names]
    contacts[:, foot_indices] = 1.0
    motion_lib.contacts = contacts

    motion_lib.length_starts = _torch.tensor([0, num_frames], dtype=_torch.long)
    motion_lib.motion_num_frames = _torch.tensor([num_frames, num_frames], dtype=_torch.long)
    motion_lib.motion_dt = _torch.tensor([1.0 / fps, 1.0 / fps])
    motion_lib.motion_lengths = _torch.tensor([(num_frames - 1) / fps, (num_frames - 1) / fps])
    motion_lib.motion_weights = _torch.tensor([1.0, 1.0])
    motion_lib.motion_files = ("motion_0_standing", "motion_1_stretched")

    pt_path = tmp_path / "two_motion.pt"
    motion_lib.save_to_file(pt_path)
    return str(pt_path)
```

Add to `tests/eval/test_clip_admission_suite.py`:

```python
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
```

- [ ] **Step 2: Run and verify it fails**

```bash
python -m pytest tests/eval/test_clip_admission_suite.py -v -k selects_requested_motion_index
```

Expected: `TypeError: run_clip_admission() got an unexpected keyword argument 'motion_id'`.

- [ ] **Step 3: Add `motion_id` support to `run_clip_admission`**

In `knockout/eval/suites/clip_admission.py`:

```python
def run_clip_admission(
    motion_file: str,
    source_topology: SourceTopology,
    skip_topology_checks: bool = False,
    device: str = "cuda",
    run_root: Path | None = None,
    motion_id: int = 0,
) -> tuple[SuiteResult, ClipReplay | None]:
    """Returns the suite result alongside the Genesis-replayed ClipReplay (or
    None if a check failed before replay ran, e.g. finite_motion_data) --
    letting a caller (e.g. tools/eval/admit_clips.py's --render-dir) render
    the pose it just admitted without paying for a second Genesis pass.
    motion_id selects which motion to validate out of a possibly
    multi-motion library file (e.g. the shipped BONES-SEED mini corpus
    packs 61 motions into one .pt) -- defaults to 0 for the common
    single-motion-per-file case (one clip = one converter output)."""
    if skip_topology_checks and source_topology != SourceTopology.SOMA_SUBSELECT:
        raise ValueError(
            "skip_topology_checks is only permitted for a soma_subselect source "
            "already verified once through the real Genesis pipeline."
        )

    result = SuiteResult(suite_name="clip_admission")
    replay: ClipReplay | None = None
    session = GenesisEvalSession(motion_file=motion_file, device=device)
    session.setup()

    try:
        start = int(session.motion_lib.length_starts[motion_id].item())
        num_frames = int(session.motion_lib.motion_num_frames[motion_id].item())
        end = start + num_frames

        result.add(
            finite_motion_data(
                session.motion_lib.gts[start:end],
                session.motion_lib.grs[start:end],
                session.motion_lib.dps[start:end],
            )
        )
        if not result.passed:
            return result, replay

        kinematic_info = session.kinematic_info
        # bone_length_invariant reads the RAW clip (motion_lib.gts), not the
        # Genesis replay: KinematicReplayControl drives the sim from dof_pos
        # + root state only (ResetState never carries rigid_body_pos --
        # confirmed against its docstring and reset_envs), so Genesis
        # recomputes body positions via its own rigid-skeleton FK, which
        # enforces constant bone length by construction regardless of what
        # the raw clip says. A retargeting/subselection bug (index mismatch,
        # dropped/duplicated body) corrupts the raw clip's own gts, which is
        # exactly what this check exists to catch -- checking the
        # Genesis-replayed reconstruction instead would silently mask it.
        result.add(
            bone_length_invariant(session.motion_lib.gts[start:end], kinematic_info.parent_indices)
        )

        mjcf_path = mjcf_path_from_robot_config(session.env.robot_config)
        body_radii = body_bounding_radii(mjcf_path)
        mjcf_exclude_pairs = self_collision_exclusion_pairs(mjcf_path)

        replay = session.replay_motion(motion_id=motion_id)
        foot_body_indices = [kinematic_info.body_names.index(name) for name in FOOT_BODY_NAMES]

        result.add(
            self_penetration_within_bound(
                replay.rigid_body_pos,
                kinematic_info.body_names,
                kinematic_info.parent_indices,
                body_radii,
                mjcf_exclude_pairs,
            )
        )

        result.add(
            load_fidelity_to_reference(replay.dof_pos, replay.reference_dof_pos, kinematic_info.hinge_axes_map)
        )

        if replay.reference_contacts is not None:
            robust_contacts = robust_planted_mask(
                replay.rigid_body_pos, replay.reference_contacts, foot_body_indices
            )
            result.add(foot_slide_within_bound(replay.rigid_body_pos, robust_contacts, foot_body_indices))
            result.add(
                root_xy_within_foot_stance_hull(replay.rigid_body_pos, robust_contacts, foot_body_indices)
            )
            result.add(
                foot_up_axis_near_vertical(replay.rigid_body_rot, robust_contacts, foot_body_indices)
            )

        result.add(
            joint_angles_within_generic_ceiling(
                replay.dof_pos, kinematic_info.dof_names, GENERIC_HINGE_CEILING_RAD
            )
        )

        if source_topology == SourceTopology.NON_SOMA_RETARGETED or not skip_topology_checks:
            result.add(
                left_right_sides_not_swapped(
                    replay.rigid_body_pos,
                    replay.rigid_body_rot[:, 0, :],
                    kinematic_info.body_names,
                    kinematic_info.local_pos,
                    kinematic_info.parent_indices,
                )
            )
    finally:
        session.close()

    write_run(
        result,
        root=run_root or RUNS_EVAL_ROOT,
        extra={
            "motion_file": motion_file,
            "motion_id": motion_id,
            "source_topology": source_topology.value,
            "admits_kinematically": result.passed,
            "dynamic_trackability": "unverified",
        },
    )
    return result, replay
```

(This is the full function with Tasks 1/2/4's fixes and the new `motion_id`/slicing all present together — replace the whole function body in the file.)

- [ ] **Step 4: Run and verify it passes**

```bash
python -m pytest tests/eval/test_clip_admission_suite.py -v
```

Expected: all passed, including the new `test_run_clip_admission_selects_requested_motion_index`.

- [ ] **Step 5: Add `--motion-index` to `admit_clips.py`**

In `tools/eval/admit_clips.py`, add the argument and thread it through:

```python
    parser.add_argument("--motion-index", type=int, default=0, help="Motion index within the file to admit.")
```

```python
    result, replay = run_clip_admission(
        motion_file=args.motion_file,
        source_topology=SourceTopology(args.source_topology),
        skip_topology_checks=args.skip_topology_checks,
        device=args.device,
        run_root=args.run_root,
        motion_id=args.motion_index,
    )
```

- [ ] **Step 6: Write the failing test for the render CLI**

```python
# tests/eval/test_cli_tools.py -- add this test and import
from tools.eval.render_motion import main as render_motion_main


def test_render_motion_cli_writes_two_mp4s(tmp_path, monkeypatch):
    motion_file = make_soma23_standing_motion_pt(tmp_path, num_frames=3)
    out_dir = tmp_path / "render"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "render_motion.py",
            "--motion-file",
            motion_file,
            "--motion-index",
            "0",
            "--out-dir",
            str(out_dir),
        ],
    )

    assert render_motion_main() == 0
    assert (out_dir / "front.mp4").exists()
    assert (out_dir / "side.mp4").exists()
```

- [ ] **Step 7: Run and verify it fails**

```bash
python -m pytest tests/eval/test_cli_tools.py -v -k render_motion
```

Expected: `ModuleNotFoundError: No module named 'tools.eval.render_motion'`.

- [ ] **Step 8: Implement `tools/eval/render_motion.py`**

```python
"""CLI: render an arbitrary motion index from a MotionLib via the MuJoCo
visual oracle for human eyeball inspection -- decoupled from clip-admission
pass/fail, since picking the calibration clip (training-pipeline-design.md
Sec 5.2 step 1) and curating combat clips (Sec 4.1) both need to *look at*
a clip before any check has been calibrated against it."""
import argparse
import sys
from pathlib import Path

from knockout.eval.harness import GenesisEvalSession, mjcf_path_from_robot_config
from knockout.eval.render import load_mujoco_oracle, render_front_and_side


def main() -> int:
    parser = argparse.ArgumentParser(description="Render a MotionLib motion index for visual inspection.")
    parser.add_argument("--motion-file", required=True, help="Path to a MotionLib .pt file")
    parser.add_argument("--motion-index", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    session = GenesisEvalSession(motion_file=args.motion_file, device=args.device)
    session.setup()
    try:
        replay = session.replay_motion(motion_id=args.motion_index)
        model, data = load_mujoco_oracle(mjcf_path_from_robot_config(session.env.robot_config))
        outputs = render_front_and_side(
            model,
            data,
            replay.rigid_body_pos[:, 0, :],
            replay.rigid_body_rot[:, 0, :],
            replay.dof_pos,
            out_dir=args.out_dir,
        )
    finally:
        session.close()

    for camera_name, path in outputs.items():
        print(f"rendered {camera_name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 9: Run and verify it passes**

```bash
python -m pytest tests/eval/test_cli_tools.py -v -k render_motion
```

Expected: 1 passed.

- [ ] **Step 10: Run the full fast suite**

```bash
python -m pytest tests/eval -v
```

Expected: same pass count as before plus the new tests from this task.

- [ ] **Step 11: Commit**

```bash
git add knockout/eval/suites/clip_admission.py tools/eval/admit_clips.py tools/eval/render_motion.py \
        tests/eval/test_clip_admission_suite.py tests/eval/conftest.py tests/eval/test_cli_tools.py
git commit -m "$(cat <<'EOF'
feat(eval): support selecting a motion index + a standalone render CLI

run_clip_admission always validated motion index 0 of whatever file it
was given, with no way to target one motion out of a multi-motion
library (e.g. the shipped 61-motion BONES-SEED mini corpus). Adds a
motion_id parameter (sliced correctly through finite/bone-length checks,
not just replay) and --motion-index on admit_clips.py. render_motion.py
lets a human eyeball any candidate clip before admission has even been
calibrated against it -- needed to pick the Sec 5.2 calibration clip.
EOF
)"
```

---

### Task 6: Pick the known-good clip and validate the recalibrated suite against it

**This task has human-judgment steps that cannot be automated** — per §5.2 step 1, the calibration clip must be "eyeballed as correct by a human," not chosen programmatically.

**Files:** none (produces run artifacts + a scratch note for Task 8's findings doc)

- [ ] **Step 1: Render 10 candidate clips from the shipped BONES-SEED mini corpus**

```bash
for i in 0 1 2 3 4 5 6 7 8 9; do
  python -m tools.eval.render_motion \
    --motion-file third_party/ProtoMotions/data/motion_for_trackers/soma23_bones_seed_mini.pt \
    --motion-index $i \
    --out-dir runs/eval/candidate_calibration_clips/motion_$i
done
```

Expected: `runs/eval/candidate_calibration_clips/motion_{0..9}/{front,side}.mp4` all exist.

- [ ] **Step 2 (HUMAN ACTION — cannot be automated): watch the candidates and pick one**

Watch each `motion_<i>/front.mp4` (and `side.mp4` if the front view is ambiguous). Per §5.2 step 1, pick a **simple locomotion clip** (walking or standing, no combat/acrobatics, no obvious floor penetration or foot-skating visible by eye) to serve as the calibration ground truth. Record the chosen index — call it `KNOWN_GOOD_INDEX` for the rest of this task. Do not proceed until a human has confirmed the choice; do not default to index 0 without watching it (index 0 is exactly the clip already known to contain problems under the OLD suite — that is a reason to *look closely*, not to skip the look).

- [ ] **Step 3: Run the recalibrated suite against the known-good clip**

```bash
python -m tools.eval.admit_clips \
  --motion-file third_party/ProtoMotions/data/motion_for_trackers/soma23_bones_seed_mini.pt \
  --motion-index <KNOWN_GOOD_INDEX> \
  --source-topology soma_subselect \
  --run-root runs/eval/recalibration/known_good_clip \
  --render-dir runs/eval/recalibration/known_good_clip/render
```

Record the full printed check-by-check output and the exit code. If every check passes: proceed to Step 4. If any check still fails, do not loosen its threshold — read the `evidence` field, determine whether the failure is genuine (this clip really does have that defect — pick a different candidate from Step 1 and retry) or reveals a fifth calibration bug not yet named in this plan (stop, do not silently patch around it, and surface it as a new finding for Task 8's findings doc and a follow-up decision).

- [ ] **Step 4: Watch the rendered admission video and confirm visually**

```bash
ls runs/eval/recalibration/known_good_clip/render/
```

Open `front.mp4` and `side.mp4`. Confirm the rendered motion visually matches what was eyeballed in Step 2 (this exercises the round-trip through the MuJoCo oracle, not just the raw candidate render) and looks physically plausible (no obvious foot-through-floor, no limb inversion). Record this visual confirmation in the Task 8 findings doc — "charts gate the metrics, rendered video gates the visual" (§5.2 step 1) means neither substitutes for the other.

- [ ] **Step 5: Re-run the suite against the original failing clip (motion index 0) to see which checks flip**

```bash
python -m tools.eval.admit_clips \
  --motion-file third_party/ProtoMotions/data/motion_for_trackers/soma23_bones_seed_mini.pt \
  --motion-index 0 \
  --source-topology soma_subselect \
  --run-root runs/eval/recalibration/shipped_mini_index0_post_fix
```

Record the full output. Compare against the pre-fix result at `runs/soma_replay_probe/shipped_mini/clip_admission_20260709-100207/result.json` check-by-check:
- `left_right_sides_not_swapped` and `load_fidelity_to_reference` are check-logic bugs (Tasks 1 and 4) — expect these to flip to passing regardless of this specific clip's content.
- `foot_slide_within_bound`, `root_xy_within_foot_stance_hull`, `foot_up_axis_near_vertical`, and `self_penetration_within_bound` depend on this clip's actual motion content as well as the fix — record honestly whether they flip, and if any still fails, read its `evidence` and state in the findings doc whether that looks like a genuine defect in this specific clip (plausible — it was never the calibration clip) or a sign the fix needs more work. Do not force a pass.

- [ ] **Step 6: Save a scratch note of both result.json files' full contents**

Copy the two `result.json` files (or their paths) into a scratch note for Task 8 — this task produces the evidence Task 8's findings doc cites; it does not write the doc itself.

---

### Task 7: Complete Gate 1c — the raw BONES-SEED BVH provenance path

**Why this is required for the promotion in Task 8:** per §5.2 step 4, admission cannot be promoted to a blocking gate until the actual raw-BVH-to-`.motion` path (not the shipped pre-converted mini `.pt`) has been exercised at least once. This was attempted during the spike and blocked on Hugging Face's gated-dataset license click-through (`GatedRepoError: 401`) — that blocker has not changed unless a human completes it now.

**Files:** none (only downloads a sample + runs existing vendored/project tooling)

- [ ] **Step 1 (HUMAN ACTION — cannot be automated): obtain HF access**

The user must, with their own Hugging Face account:
1. Visit `https://huggingface.co/datasets/bones-studio/seed`, log in, and accept the BONES-SEED license terms.
2. Generate a read-scoped access token at `https://huggingface.co/settings/tokens`.
3. Provide the token to this environment, e.g. `export HF_TOKEN=hf_...` (or `huggingface-cli login`).

Do not proceed to Step 2 until this is confirmed done (`echo $HF_TOKEN` prints a non-empty value, or `huggingface-cli whoami` succeeds).

- [ ] **Step 2: Download exactly one raw BVH clip**

```python
from huggingface_hub import HfApi, hf_hub_download

api = HfApi()
files = api.list_repo_files("bones-studio/seed", repo_type="dataset")
bvh_files = [f for f in files if f.startswith("soma_uniform/bvh/") and f.endswith(".bvh")]
print(bvh_files[0])  # pick the first one deterministically

sample_bvh = hf_hub_download(
    repo_id="bones-studio/seed", repo_type="dataset", filename=bvh_files[0],
    local_dir="runs/eval/bones_seed_raw_bvh",
)
print(sample_bvh)
```

Expected: prints a path like `runs/eval/bones_seed_raw_bvh/soma_uniform/bvh/<date>/<name>.bvh`. If `list_repo_files`/`hf_hub_download` raises a 403/`GatedRepoError`, Step 1's license acceptance has not propagated to this token yet — re-check Step 1, do not retry with a different auth method.

- [ ] **Step 3: Convert it with `convert_soma23_bvh_to_proto.py`**

```bash
cd third_party/ProtoMotions
python data/scripts/convert_soma23_bvh_to_proto.py \
  --input-dir /home/annguyen/src/knockout-lab-v2/runs/eval/bones_seed_raw_bvh \
  --output-dir /home/annguyen/src/knockout-lab-v2/runs/eval/bones_seed_self_converted \
  --input-fps 120 --output-fps 30 --force-remake
cd /home/annguyen/src/knockout-lab-v2
```

Expected: one `.motion` file under `runs/eval/bones_seed_self_converted/`. If the converter's quality filter rejects the clip (floor-penetration, velocity-spike, or sustained-airborne rejection, per `deep-dive-bones-seed.md` §3), it skips the file rather than erroring — go back to Step 2 and pick the next `bvh_files[i]` instead; this is expected converter behavior, not a bug.

- [ ] **Step 4: Run the recalibrated admission suite against the self-converted raw clip**

```bash
python -m tools.eval.admit_clips \
  --motion-file runs/eval/bones_seed_self_converted/<path-to-the-.motion-file> \
  --source-topology soma_subselect \
  --run-root runs/eval/recalibration/bones_seed_bvh_provenance \
  --render-dir runs/eval/recalibration/bones_seed_bvh_provenance/render
```

- [ ] **Step 5: Record the exact result**

Same discipline as Task 6 — copy the full `result.json` into the scratch note, whether it passes or fails, for Task 8. This is Gate 1c's actual completion evidence: a genuine self-penetration/foot-slide/handedness failure here is real information about the raw-BVH path, not something to loosen a check to pass.

---

### Task 8: Promote admission to a blocking gate — findings doc, lessons-learned addendum, CLAUDE.md update

**Files:**
- Create: `docs/superpowers/specs/2026-07-09-clip-admission-recalibration-findings.md`
- Modify: `docs/lessons-learned.md`
- Modify: `CLAUDE.md`

- [ ] **Step 1: Confirm the full fast suite is green**

```bash
python -m pytest tests/eval -v
```

Expected: all passed (this is the final regression gate before promoting anything).

- [ ] **Step 2: Write the findings doc**

Using the scratch notes from Tasks 6 and 7, write `docs/superpowers/specs/2026-07-09-clip-admission-recalibration-findings.md` following the same structure as `2026-07-09-soma-stack-spike-findings.md`: one section per fix (quote the before/after `result.json` evidence for each of the four bugs), the known-good clip's identity and confirmation (Task 6), the Gate 1c raw-BVH result (Task 7), and an explicit verdict sentence: admission is promoted from advisory to a **blocking** gate on all downstream training stages (Stage C onward) as of this doc, per training-pipeline-design.md §5.2 step 5. State plainly whether every check passed for the right reason on the known-good clip, and whether the shipped-mini index-0 clip fully or partially recovered — do not overclaim a "trainable" verdict (§5.3: admission eliminates failure, it never predicts success).

- [ ] **Step 3: Add the reusable lesson to `docs/lessons-learned.md`**

Add one bullet to Section 4 ("Observation / state correctness and quality"), generically stated (no run IDs or project-specific paths), covering the pattern all four fixes shared:

```markdown
- **4.7 A gate that trusts a derived label, or a raw multi-parameter angle representation, at face value inherits every upstream bug in how that label/representation was produced.** Four related failure shapes: (a) comparing a directional quantity in a fixed reference frame that itself rotates with the subject (a yawed character's left/right separation) silently degrades — compare in the subject's own frame first. (b) a converter-produced contact/event label can be wrong at the label-production stage; a downstream check that consumes it uncritically inherits that error and can cascade into several seemingly-independent failures that are really one bug — cross-validate the label against independent kinematic evidence before trusting it. (c) an isotropic (spherical) bounding proxy for an elongated shape, sized by its longest axis, overstates the shape in its shorter axes — use a less axis-biased proxy (e.g. a geometric mean of extents) or a direction-aware one. (d) a multi-parameter angle decomposition (e.g. 3 sequential hinge angles approximating a ball joint) is generally non-unique — two very different-looking parameter triples can represent the identical physical state (a verifiable closed-form "flip" exists for standard Euler-angle decompositions). Comparing such representations element-wise reports a large error for an identical state; reconstruct the actual physical quantity (the orientation) and compare that.
```

- [ ] **Step 4: Update `CLAUDE.md`'s "Current state" section**

Update the final paragraph to reflect that the clip-admission gate recalibration (this plan) is complete and admission is now a blocking gate, and that the next active work is Stage C (Mimic stand/walk foundation training) per `docs/superpowers/specs/2026-07-09-soma-stack-training-pipeline-design.md` §6 — gated on the combat-clip curation (§4.1) and stat-conditioning dimension lock (§8) remaining open per that doc's own phasing table, which are not part of this plan.

- [ ] **Step 5: Commit**

```bash
git add docs/superpowers/specs/2026-07-09-clip-admission-recalibration-findings.md docs/lessons-learned.md CLAUDE.md
git commit -m "$(cat <<'EOF'
docs: promote clip-admission to a blocking gate; record recalibration findings

All four suite-calibration bugs from the SOMA-stack spike are fixed and
verified against a human-eyeballed known-good clip and a completed Gate
1c raw-BONES-SEED-BVH pass. Admission is now a blocking gate on all
downstream training stages, per training-pipeline-design.md Sec 5.2.
EOF
)"
```

---

## Self-review checklist (for whoever executes this plan)

- **Spec coverage:** Task 1 = bucket 1's handedness bug; Task 2 = bucket 1's contact-label bug (3 checks, 1 fix); Task 3 = bucket 1's self-penetration bug; Task 4 = bucket 2's load-fidelity bug; Task 6+7 = §5.2 steps 1–4 (known-good clip, re-run, Gate 1c); Task 8 = §5.2 step 5 (promote to blocking) + §5.3 (verdict honesty). Every named item in training-pipeline-design.md §5.1/§5.2 has a task.
- **No placeholders:** every code block above is complete and runnable as shown; every numeric threshold is either unchanged from the current code or derived and justified inline (geometric-mean radius, 0.5 m/frame plausibility ceiling); no TBD/"add validation later" language.
- **Type/signature consistency:** `left_right_sides_not_swapped(rigid_body_pos, root_rot, body_names, local_pos, parent_indices, ...)`, `load_fidelity_to_reference(replayed_dof_pos, reference_dof_pos, hinge_axes_map, tol=...)`, and `run_clip_admission(..., motion_id: int = 0)` are used identically across every task that touches them (Tasks 1/4/5's suite wiring, Task 6's CLI invocations).
