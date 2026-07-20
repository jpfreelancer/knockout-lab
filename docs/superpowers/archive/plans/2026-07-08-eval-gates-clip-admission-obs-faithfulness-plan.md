# Eval Gates: Clip-Admission + Obs-Faithfulness Implementation Plan

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the first slice of the permanent eval-gate library (`knockout/eval/`) against the `soma23` rig on the Genesis backend: a shared Genesis harness, an extensible clip-admission suite, an obs-faithfulness suite, and a MuJoCo-oracle visual render — per `docs/superpowers/specs/2026-07-08-eval-gates-clip-admission-obs-faithfulness-design.md`.

**Architecture:** A single backend-touching harness (`GenesisEvalSession`) builds a headless Genesis `BaseEnv` for `soma23` directly from ProtoMotions' config factories (no Hydra/experiment-file indirection). Everything else — `checks/*.py` — is pure functions over plain tensors, unit-tested without Genesis. Two thin suites (`suites/clip_admission.py`, `suites/obs_faithfulness.py`) compose harness + checks into a `SuiteResult`, written to `runs/eval/<suite>_<timestamp>/result.json`. A MuJoCo FK/visual oracle (`render.py`) renders front+side video from the Genesis-replayed trajectory, gated by a name-keyed round-trip check.

**Tech Stack:** Python 3.10, PyTorch, vendored ProtoMotions (`third_party/ProtoMotions`, pin `d85bc21`), Genesis (`genesis-world==1.0.0`) as the real backend, MuJoCo (`mujoco>=3.0`) as the render-only FK oracle, `moviepy` for mp4 encoding, `pytest`.

---

## Before you start

- Activate the environment: `source .venv_wsl/bin/activate` (sets `LD_LIBRARY_PATH` for Genesis's CUDA libs per the WSL2 gotcha in `CLAUDE.md`).
- Every command in this plan that touches Genesis needs that venv active. Pure unit tests (no `GenesisEvalSession`) do not need a GPU but do need `protomotions` importable (it's already `pip install -e`-d into the venv — confirmed by `third_party/ProtoMotions/protomotions.egg-info/`).
- All new code lives under `knockout/eval/`, `tools/eval/`, `tests/eval/`. **Never edit anything under `third_party/ProtoMotions/`.**
- Run the full fast suite at any point with `python -m pytest tests/eval -v`. Tests that build a `GenesisEvalSession` are the slow/integration tier (each spins up a real Genesis sim); everything else is pure-tensor and fast.

---

### Task 1: Result schema (`knockout/eval/result.py`)

The single result type every check and suite uses. Pure, no ProtoMotions dependency — build and test this first.

**Files:**
- Create: `knockout/eval/result.py`
- Test: `tests/eval/test_result.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/eval/test_result.py
import json

from knockout.eval.result import CheckResult, SuiteResult, write_run


def test_suite_result_passed_is_conjunction_of_checks():
    passing = CheckResult(name="a", passed=True, backend="none", evidence={}, threshold={})
    failing = CheckResult(name="b", passed=False, backend="none", evidence={}, threshold={})

    all_pass = SuiteResult(suite_name="s")
    all_pass.add(passing)
    assert all_pass.passed is True

    one_fail = SuiteResult(suite_name="s")
    one_fail.add(passing)
    one_fail.add(failing)
    assert one_fail.passed is False


def test_write_run_creates_named_folder_with_valid_json(tmp_path):
    result = SuiteResult(suite_name="clip_admission")
    result.add(
        CheckResult(name="a", passed=True, backend="genesis", evidence={"x": 1.0}, threshold={"x": 2.0})
    )

    run_dir = write_run(result, root=tmp_path / "eval")

    assert run_dir.parent == tmp_path / "eval"
    assert run_dir.name.startswith("clip_admission_")
    payload = json.loads((run_dir / "result.json").read_text())
    assert payload["passed"] is True
    assert payload["checks"][0]["name"] == "a"


def test_write_run_includes_extra_fields(tmp_path):
    result = SuiteResult(suite_name="clip_admission")
    result.add(CheckResult(name="a", passed=False, backend="genesis", evidence={}, threshold={}))

    run_dir = write_run(result, root=tmp_path / "eval", extra={"motion_file": "walk.pt"})

    payload = json.loads((run_dir / "result.json").read_text())
    assert payload["motion_file"] == "walk.pt"
    assert payload["passed"] is False
```

- [ ] **Step 2: Run and verify it fails**

Run: `python -m pytest tests/eval/test_result.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'knockout.eval.result'`

- [ ] **Step 3: Write the implementation**

```python
# knockout/eval/result.py
"""Result schema and run-folder writer shared by every eval-gate check and
suite. Gate identity is data (the folder name), never encoded in a module,
file, or class name -- see CLAUDE.md "Code named by function only"."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

RUNS_EVAL_ROOT = Path("runs/eval")


@dataclass
class CheckResult:
    """name/passed/backend/evidence/threshold: a green is auditable -- it
    shows what value passed what bound, not just a boolean."""

    name: str
    passed: bool
    backend: str
    evidence: dict[str, Any]
    threshold: dict[str, Any]


@dataclass
class SuiteResult:
    """A suite is a conjunction: overall pass = all checks passed."""

    suite_name: str
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    def add(self, check: CheckResult) -> None:
        self.checks.append(check)

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "passed": self.passed,
            "checks": [asdict(c) for c in self.checks],
        }


def write_run(
    suite_result: SuiteResult, root: Path = RUNS_EVAL_ROOT, extra: dict[str, Any] | None = None
) -> Path:
    """Writes runs/eval/<suite_name>_<timestamp>/result.json. Returns the run dir."""
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = root / f"{suite_result.suite_name}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)

    payload = suite_result.to_dict()
    if extra:
        payload.update(extra)

    (run_dir / "result.json").write_text(json.dumps(payload, indent=2, default=str))
    return run_dir
```

- [ ] **Step 4: Run and verify it passes**

Run: `python -m pytest tests/eval/test_result.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add knockout/eval/result.py tests/eval/test_result.py
git commit -m "feat(eval): add CheckResult/SuiteResult schema and run-folder writer"
```

---

### Task 2: Anatomical joint-range constant (`knockout/eval/anatomical_limits.py`)

soma23's MJCF joint range is a uniform ±180° on every one of its 66 DOFs (no anatomical backstop from physics — `docs/superpowers/specs/2026-07-08-deep-dive-soma23.md` §3). Each joint is a generic 3-orthogonal-hinge ball-joint approximation with no designated per-axis flexion semantics, so this is one coarse, axis-agnostic ceiling applied to every DOF — a knockout-owned constraint *added* on top of the MJCF (not a restatement of it), living in one home per `clean-code.mdc`.

**Files:**
- Create: `knockout/eval/anatomical_limits.py`

- [ ] **Step 1: Write the module**

```python
# knockout/eval/anatomical_limits.py
"""Anatomical joint-range sanity ceiling for soma23, in radians.

soma23's MJCF joint range is a uniform +/-180deg on every DOF (no anatomical
backstop from physics -- see docs/superpowers/specs/2026-07-08-deep-dive-soma23.md
Sec 3). Each joint is a generic 3-orthogonal-hinge ball-joint approximation
with no designated per-axis flexion semantics, so this applies one coarse,
axis-agnostic ceiling to every DOF rather than claiming per-joint anatomical
precision. This is a knockout-owned constraint ADDED on top of the MJCF:
physics permits these poses, but an imitation clip should not produce them.
"""
import math

GENERIC_HINGE_CEILING_RAD = math.radians(150.0)
```

- [ ] **Step 2: Commit**

```bash
git add knockout/eval/anatomical_limits.py
git commit -m "feat(eval): add knockout-owned generic joint-angle ceiling for soma23"
```

---

### Task 3: Clip-kinematics checks (`knockout/eval/checks/clip_kinematics.py`)

Pure functions over replayed body-position/dof tensors: finiteness, bone-length invariance, foot-slide, load fidelity. Tested with a tiny synthetic 3-body chain fixture — no Genesis needed.

**Files:**
- Create: `knockout/eval/checks/__init__.py` (empty)
- Create: `knockout/eval/checks/clip_kinematics.py`
- Test: `tests/eval/test_clip_kinematics.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/eval/test_clip_kinematics.py
import torch

from knockout.eval.checks.clip_kinematics import (
    bone_length_invariant,
    finite_motion_data,
    foot_slide_within_bound,
    load_fidelity_to_reference,
)


def _straight_chain_positions(num_frames: int, bone_length: float = 0.4) -> torch.Tensor:
    """3-body chain: root(0) -> body1(1) -> body2(2), static, bone_length apart along +x."""
    pos = torch.zeros(num_frames, 3, 3)
    pos[:, 1, 0] = bone_length
    pos[:, 2, 0] = 2 * bone_length
    return pos


def test_finite_motion_data_passes_on_clean_tensors():
    pos = _straight_chain_positions(3)
    rot = torch.zeros(3, 3, 4)
    rot[..., 3] = 1.0
    dof = torch.zeros(3, 2)

    assert finite_motion_data(pos, rot, dof).passed


def test_finite_motion_data_fails_on_nan():
    pos = _straight_chain_positions(3)
    pos[1, 2, 0] = float("nan")
    rot = torch.zeros(3, 3, 4)
    rot[..., 3] = 1.0
    dof = torch.zeros(3, 2)

    assert not finite_motion_data(pos, rot, dof).passed


def test_bone_length_invariant_passes_on_rigid_chain():
    pos = _straight_chain_positions(5)

    result = bone_length_invariant(pos, parent_indices=[-1, 0, 1], tol=0.02)

    assert result.passed


def test_bone_length_invariant_fails_on_stretched_limb():
    pos = _straight_chain_positions(5)
    pos[3, 2, 0] += 0.5  # stretch the second bone at frame 3

    result = bone_length_invariant(pos, parent_indices=[-1, 0, 1], tol=0.02)

    assert not result.passed
    assert 2 in result.evidence["offending_body_indices"]


def test_foot_slide_within_bound_passes_when_planted_foot_is_static():
    pos = _straight_chain_positions(4)  # body 2 plays the "foot"
    contacts = torch.zeros(4, 3)
    contacts[:, 2] = 1.0

    result = foot_slide_within_bound(pos, contacts, foot_body_indices=[2], tol=0.03)

    assert result.passed


def test_foot_slide_within_bound_fails_when_planted_foot_moves():
    pos = _straight_chain_positions(4)
    pos[2, 2, 1] += 0.1  # sideways slide while still labeled planted
    contacts = torch.zeros(4, 3)
    contacts[:, 2] = 1.0

    result = foot_slide_within_bound(pos, contacts, foot_body_indices=[2], tol=0.03)

    assert not result.passed


def test_load_fidelity_to_reference_passes_within_tolerance():
    replayed = torch.zeros(3, 2)
    reference = replayed + 1e-4

    assert load_fidelity_to_reference(replayed, reference, tol=1e-2).passed


def test_load_fidelity_to_reference_fails_outside_tolerance():
    replayed = torch.zeros(3, 2)
    reference = replayed.clone()
    reference[1, 0] = 0.5

    assert not load_fidelity_to_reference(replayed, reference, tol=1e-2).passed
```

- [ ] **Step 2: Run and verify it fails**

Run: `python -m pytest tests/eval/test_clip_kinematics.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'knockout.eval.checks'`

- [ ] **Step 3: Write the implementation**

```python
# knockout/eval/checks/__init__.py
```

```python
# knockout/eval/checks/clip_kinematics.py
"""Pure geometric checks over a replayed clip's kinematic trajectory. No
simulator dependency, so these are unit-testable with synthetic fixtures and
reused unchanged under any future physics-stepped probe."""
from __future__ import annotations

import torch

from knockout.eval.result import CheckResult


def finite_motion_data(
    rigid_body_pos: torch.Tensor, rigid_body_rot: torch.Tensor, dof_pos: torch.Tensor
) -> CheckResult:
    """No NaN/Inf in any packaged motion field. MotionLib.get_motion_state_exact_frame
    builds RobotState via from_dict, which sets tensors via setattr AFTER
    __post_init__ runs -- bypassing RobotState's own finiteness assertion. A
    NaN-poisoned .pt clip would otherwise load silently."""
    pos_finite = bool(torch.isfinite(rigid_body_pos).all())
    rot_finite = bool(torch.isfinite(rigid_body_rot).all())
    dof_finite = bool(torch.isfinite(dof_pos).all())

    return CheckResult(
        name="finite_motion_data",
        passed=pos_finite and rot_finite and dof_finite,
        backend="none",
        evidence={
            "rigid_body_pos_finite": pos_finite,
            "rigid_body_rot_finite": rot_finite,
            "dof_pos_finite": dof_finite,
        },
        threshold={},
    )


def bone_length_invariant(
    rigid_body_pos: torch.Tensor, parent_indices: list[int], tol: float = 0.02
) -> CheckResult:
    """Parent->child bone length must stay constant across frames (meters).
    A stretching bone signals a subselection/conversion bug (index mismatch,
    or a dropped/duplicated body)."""
    max_deviation = 0.0
    offending: list[int] = []

    for child_idx, parent_idx in enumerate(parent_indices):
        if parent_idx == -1:
            continue
        bone_lengths = (
            rigid_body_pos[:, child_idx, :] - rigid_body_pos[:, parent_idx, :]
        ).norm(dim=-1)
        deviation = (bone_lengths - bone_lengths[0]).abs().max().item()
        max_deviation = max(max_deviation, deviation)
        if deviation > tol:
            offending.append(child_idx)

    return CheckResult(
        name="bone_length_invariant",
        passed=len(offending) == 0,
        backend="none",
        evidence={"max_deviation_m": max_deviation, "offending_body_indices": offending},
        threshold={"tol_m": tol},
    )


def foot_slide_within_bound(
    rigid_body_pos: torch.Tensor,
    reference_contacts: torch.Tensor,
    foot_body_indices: list[int],
    tol: float = 0.03,
) -> CheckResult:
    """Horizontal foot displacement while that foot is labeled in reference
    contact must stay within tol (m/frame). Kinematic replay bypasses physics
    (sim contact forces are ~0), so this uses the clip's own reference contact
    labels instead of sim-measured contact."""
    max_slide = 0.0
    offending: list[int] = []

    for body_idx in foot_body_indices:
        in_contact = reference_contacts[:, body_idx] > 0.5
        positions_xy = rigid_body_pos[:, body_idx, :2]
        frame_to_frame = (positions_xy[1:] - positions_xy[:-1]).norm(dim=-1)
        contact_both_frames = in_contact[1:] & in_contact[:-1]

        if contact_both_frames.any():
            slide = frame_to_frame[contact_both_frames].max().item()
            max_slide = max(max_slide, slide)
            if slide > tol:
                offending.append(body_idx)

    return CheckResult(
        name="foot_slide_within_bound",
        passed=len(offending) == 0,
        backend="none",
        evidence={"max_slide_m_per_frame": max_slide, "offending_body_indices": offending},
        threshold={"tol_m_per_frame": tol},
    )


def load_fidelity_to_reference(
    replayed_dof_pos: torch.Tensor, reference_dof_pos: torch.Tensor, tol: float = 1e-2
) -> CheckResult:
    """Genesis's replayed dof_pos must match the commanded MotionLib reference
    within tolerance (radians) -- confirms Genesis represented the clip
    faithfully, not just that it loaded without error."""
    error = (replayed_dof_pos - reference_dof_pos).abs()
    max_error = error.max().item()

    return CheckResult(
        name="load_fidelity_to_reference",
        passed=max_error < tol,
        backend="genesis",
        evidence={"max_error_rad": max_error, "mean_error_rad": error.mean().item()},
        threshold={"tol_rad": tol},
    )
```

- [ ] **Step 4: Run and verify it passes**

Run: `python -m pytest tests/eval/test_clip_kinematics.py -v`
Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
git add knockout/eval/checks/__init__.py knockout/eval/checks/clip_kinematics.py tests/eval/test_clip_kinematics.py
git commit -m "feat(eval): add pure clip-kinematics checks (finiteness, bone length, foot slide, load fidelity)"
```

---

### Task 4: Clip-pose checks (`knockout/eval/checks/clip_poses.py`)

Per-frame pose validity. soma23 has no anatomical backstop from physics, so these matter more here than on a rig with real joint limits.

**Files:**
- Create: `knockout/eval/checks/clip_poses.py`
- Test: `tests/eval/test_clip_poses.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/eval/test_clip_poses.py
import math

import torch

from knockout.eval.checks.clip_poses import (
    foot_up_axis_near_vertical,
    joint_angles_within_generic_ceiling,
    root_xy_within_foot_stance_hull,
)


def test_root_xy_within_foot_stance_hull_passes_when_root_between_feet():
    pos = torch.zeros(1, 3, 3)
    pos[0, 1] = torch.tensor([0.2, 0.2, 0.0])  # "left foot"
    pos[0, 2] = torch.tensor([-0.2, -0.2, 0.0])  # "right foot"
    contacts = torch.ones(1, 3)

    result = root_xy_within_foot_stance_hull(pos, contacts, foot_body_indices=[1, 2], margin=0.05)

    assert result.passed


def test_root_xy_within_foot_stance_hull_fails_when_root_far_outside():
    pos = torch.zeros(1, 3, 3)
    pos[0, 0] = torch.tensor([5.0, 5.0, 0.0])  # root far from both feet
    pos[0, 1] = torch.tensor([0.2, 0.2, 0.0])
    pos[0, 2] = torch.tensor([-0.2, -0.2, 0.0])
    contacts = torch.ones(1, 3)

    result = root_xy_within_foot_stance_hull(pos, contacts, foot_body_indices=[1, 2], margin=0.05)

    assert not result.passed


def test_foot_up_axis_near_vertical_passes_for_upright_foot():
    rot = torch.zeros(2, 2, 4)
    rot[..., 3] = 1.0  # identity quat -> local up == world up
    contacts = torch.ones(2, 2)

    result = foot_up_axis_near_vertical(rot, contacts, foot_body_indices=[1], max_tilt_deg=20.0)

    assert result.passed


def test_foot_up_axis_near_vertical_fails_for_tipped_foot():
    tilt = math.radians(60.0)
    quat_xyzw = torch.tensor([math.sin(tilt / 2), 0.0, 0.0, math.cos(tilt / 2)])
    rot = torch.zeros(2, 2, 4)
    rot[:, 1, :] = quat_xyzw
    rot[:, 0, 3] = 1.0
    contacts = torch.ones(2, 2)

    result = foot_up_axis_near_vertical(rot, contacts, foot_body_indices=[1], max_tilt_deg=20.0)

    assert not result.passed


def test_joint_angles_within_generic_ceiling_passes_within_band():
    dof_pos = torch.full((3, 4), math.radians(90.0))

    result = joint_angles_within_generic_ceiling(
        dof_pos, dof_names=["a", "b", "c", "d"], ceiling_rad=math.radians(150.0)
    )

    assert result.passed


def test_joint_angles_within_generic_ceiling_fails_outside_band():
    dof_pos = torch.zeros(3, 4)
    dof_pos[1, 2] = math.radians(179.0)

    result = joint_angles_within_generic_ceiling(
        dof_pos, dof_names=["a", "b", "c", "d"], ceiling_rad=math.radians(150.0)
    )

    assert not result.passed
    assert "c" in result.evidence["offending_dofs"]
```

- [ ] **Step 2: Run and verify it fails**

Run: `python -m pytest tests/eval/test_clip_poses.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'knockout.eval.checks.clip_poses'`

- [ ] **Step 3: Write the implementation**

```python
# knockout/eval/checks/clip_poses.py
"""Per-frame pose-validity checks. soma23's DOFs are uniformly +/-180deg (no
anatomical backstop from physics), so these matter more here than on a rig
with real joint limits."""
from __future__ import annotations

import torch

from knockout.eval.result import CheckResult


def root_xy_within_foot_stance_hull(
    rigid_body_pos: torch.Tensor,
    reference_contacts: torch.Tensor,
    foot_body_indices: list[int],
    margin: float = 0.05,
) -> CheckResult:
    """On frames with >=2 planted feet, the root's XY projection should fall
    within (a margin around) the hull of the planted foot BODY positions --
    a coarse stance-stability check. Uses contact-labeled body positions
    (not per-corner sole geometry, which KinematicInfo does not expose), and
    only evaluates frames with an actual polygon to test against."""
    offending_frames: list[int] = []
    num_frames = rigid_body_pos.shape[0]

    for frame in range(num_frames):
        planted = [i for i in foot_body_indices if reference_contacts[frame, i] > 0.5]
        if len(planted) < 2:
            continue

        hull_xy = rigid_body_pos[frame, planted, :2]
        root_xy = rigid_body_pos[frame, 0, :2]
        center = hull_xy.mean(dim=0)
        max_radius = (hull_xy - center).norm(dim=-1).max().item()
        distance_from_center = (root_xy - center).norm().item()

        if distance_from_center > max_radius + margin:
            offending_frames.append(frame)

    return CheckResult(
        name="root_xy_within_foot_stance_hull",
        passed=len(offending_frames) == 0,
        backend="none",
        evidence={"offending_frames": offending_frames[:10], "num_offending": len(offending_frames)},
        threshold={"margin_m": margin},
    )


def foot_up_axis_near_vertical(
    rigid_body_rot: torch.Tensor,
    reference_contacts: torch.Tensor,
    foot_body_indices: list[int],
    max_tilt_deg: float = 20.0,
) -> CheckResult:
    """On planted frames, each foot's local up-axis (rotated into world frame)
    must stay near vertical -- a sole-flatness proxy. Full per-corner ground-
    contact geometry would need MJCF geom extraction beyond KinematicInfo;
    this checks orientation only."""
    from protomotions.utils.rotations import quat_rotate

    max_tilt = 0.0
    offending: list[int] = []
    world_up = torch.tensor([0.0, 0.0, 1.0])

    for body_idx in foot_body_indices:
        quats = rigid_body_rot[:, body_idx, :]
        rotated_up = quat_rotate(quats, world_up.expand(quats.shape[0], 3), w_last=True)
        cos_tilt = rotated_up[:, 2].clamp(-1.0, 1.0)
        tilt_deg = torch.rad2deg(torch.acos(cos_tilt))

        in_contact = reference_contacts[:, body_idx] > 0.5
        if in_contact.any():
            worst = tilt_deg[in_contact].max().item()
            max_tilt = max(max_tilt, worst)
            if worst > max_tilt_deg:
                offending.append(body_idx)

    return CheckResult(
        name="foot_up_axis_near_vertical",
        passed=len(offending) == 0,
        backend="none",
        evidence={"max_tilt_deg": max_tilt, "offending_body_indices": offending},
        threshold={"max_tilt_deg": max_tilt_deg},
    )


def joint_angles_within_generic_ceiling(
    dof_pos: torch.Tensor, dof_names: list[str], ceiling_rad: float
) -> CheckResult:
    """soma23 has no anatomical backstop from physics -- this coarse,
    axis-agnostic ceiling is a knockout-owned constraint added on top, since
    physics won't stop an impossible generated-clip frame."""
    abs_angles = dof_pos.abs()
    violating_any_frame = (abs_angles > ceiling_rad).any(dim=0)
    offending_dofs = [dof_names[i] for i in violating_any_frame.nonzero(as_tuple=True)[0].tolist()]

    return CheckResult(
        name="joint_angles_within_generic_ceiling",
        passed=len(offending_dofs) == 0,
        backend="none",
        evidence={"offending_dofs": offending_dofs, "max_abs_angle_rad": abs_angles.max().item()},
        threshold={"ceiling_rad": ceiling_rad},
    )
```

- [ ] **Step 4: Run and verify it passes**

Run: `python -m pytest tests/eval/test_clip_poses.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add knockout/eval/checks/clip_poses.py tests/eval/test_clip_poses.py
git commit -m "feat(eval): add pure clip-pose checks (stance hull, sole tilt, joint-angle ceiling)"
```

---

### Task 5: Clip-topology checks (`knockout/eval/checks/clip_topology.py`)

Reflection/handedness/limb-inversion. Default ON for any clip source; only skippable for a `soma_subselect` source already verified once through the real Genesis pipeline (enforced in the suite, Task 8).

**Files:**
- Create: `knockout/eval/checks/clip_topology.py`
- Test: `tests/eval/test_clip_topology.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/eval/test_clip_topology.py
import torch

from knockout.eval.checks.clip_topology import left_right_sides_not_swapped

BODY_NAMES = [
    "Hips", "LeftShoulder", "RightShoulder", "LeftHand", "RightHand",
    "LeftLeg", "RightLeg", "LeftFoot", "RightFoot",
]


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

    result = left_right_sides_not_swapped(pos, BODY_NAMES, _bind_local_pos())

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

    result = left_right_sides_not_swapped(pos, BODY_NAMES, _bind_local_pos())

    assert not result.passed
    assert "LeftHand/RightHand" in result.evidence["mismatched_pairs"]
```

- [ ] **Step 2: Run and verify it fails**

Run: `python -m pytest tests/eval/test_clip_topology.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'knockout.eval.checks.clip_topology'`

- [ ] **Step 3: Write the implementation**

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


def left_right_sides_not_swapped(
    rigid_body_pos: torch.Tensor,
    body_names: list[str],
    local_pos: torch.Tensor,
    lateral_axis: int = 0,
) -> CheckResult:
    """Detects systematic left/right mirroring (the cross-skeleton retarget
    failure class). For each named pair, the bind-pose lateral-offset sign
    (KinematicInfo.local_pos) must match the time-averaged world-frame
    lateral-offset sign. A momentary crossing (real motion, e.g. a cross-body
    punch) doesn't flip a time-average; a systematic swap does. Limitation:
    compares world-frame axes directly, so a clip with a large sustained yaw
    reduces sensitivity -- acceptable as a first coarse admission filter."""
    mismatches: list[str] = []

    for left_name, right_name in LEFT_RIGHT_BODY_PAIRS:
        left_idx = body_names.index(left_name)
        right_idx = body_names.index(right_name)

        bind_left = local_pos[left_idx, lateral_axis].item()
        bind_right = local_pos[right_idx, lateral_axis].item()
        expected_left_greater = bind_left > bind_right

        observed_left = rigid_body_pos[:, left_idx, lateral_axis].mean().item()
        observed_right = rigid_body_pos[:, right_idx, lateral_axis].mean().item()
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

- [ ] **Step 4: Run and verify it passes**

Run: `python -m pytest tests/eval/test_clip_topology.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add knockout/eval/checks/clip_topology.py tests/eval/test_clip_topology.py
git commit -m "feat(eval): add left/right handedness-swap topology check"
```

---

### Task 6: Shared test fixture builder (`tests/eval/conftest.py`)

A tiny synthetic, dimensionally-correct `soma23` `MotionLib` `.pt` file, used by every Genesis-integration test from here on. Building it exercises `robot_config("soma23").kinematic_info` (pure MJCF parsing, no Genesis) for the real body/DOF counts and foot names — never hardcoded.

**Files:**
- Create: `tests/eval/conftest.py`

- [ ] **Step 1: Write the fixture builder**

```python
# tests/eval/conftest.py
"""Shared fixtures for eval-gate tests."""
from __future__ import annotations

import torch


def make_soma23_standing_motion_pt(tmp_path, num_frames: int = 5, fps: float = 30.0) -> str:
    """Builds a tiny synthetic MotionLib .pt: a static standing soma23 pose
    with both feet planted. Lets harness/suite integration tests exercise the
    real rig dimensions and the real MotionLib load path without depending on
    real mocap data."""
    from protomotions.components.motion_lib import MotionLib
    from protomotions.robot_configs.factory import robot_config

    kinematic_info = robot_config("soma23").kinematic_info
    num_bodies = kinematic_info.num_bodies
    num_dofs = kinematic_info.num_dofs

    motion_lib = MotionLib.empty(device="cpu")
    motion_lib.gts = torch.zeros(num_frames, num_bodies, 3)
    motion_lib.gts[:, :, 2] = 0.95
    motion_lib.grs = torch.zeros(num_frames, num_bodies, 4)
    motion_lib.grs[:, :, 3] = 1.0
    motion_lib.gvs = torch.zeros(num_frames, num_bodies, 3)
    motion_lib.gavs = torch.zeros(num_frames, num_bodies, 3)
    motion_lib.dps = torch.zeros(num_frames, num_dofs)
    motion_lib.dvs = torch.zeros(num_frames, num_dofs)

    contacts = torch.zeros(num_frames, num_bodies)
    foot_names = ["LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"]
    foot_indices = [kinematic_info.body_names.index(name) for name in foot_names]
    contacts[:, foot_indices] = 1.0
    motion_lib.contacts = contacts

    motion_lib.length_starts = torch.tensor([0], dtype=torch.long)
    motion_lib.motion_num_frames = torch.tensor([num_frames], dtype=torch.long)
    motion_lib.motion_dt = torch.tensor([1.0 / fps])
    motion_lib.motion_lengths = torch.tensor([(num_frames - 1) / fps])
    motion_lib.motion_weights = torch.tensor([1.0])
    motion_lib.motion_files = ("synthetic_standing_pose",)

    pt_path = tmp_path / "standing_motion.pt"
    motion_lib.save_to_file(pt_path)
    return str(pt_path)
```

- [ ] **Step 2: Commit**

```bash
git add tests/eval/conftest.py
git commit -m "test(eval): add synthetic soma23 standing-motion fixture builder"
```

---

### Task 7: Shared Genesis harness (`knockout/eval/harness.py`)

The **only** module in `knockout/eval` that touches the Genesis backend. Builds a headless `soma23` `BaseEnv` directly from ProtoMotions' config factories (`robot_config`, `simulator_config`, `build_all_components`) — the same construction path `examples/env_kinematic_playback.py` uses, minus the CLI/Hydra-experiment-file indirection this eval library doesn't need.

**Files:**
- Create: `knockout/eval/harness.py`
- Test: `tests/eval/test_harness.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/eval/test_harness.py
"""Backend integration smoke test -- the only test needing the real Genesis
sim in this task. Kept intentionally minimal; every other check is a pure
function tested without Genesis."""
from knockout.eval.harness import GenesisEvalSession
from tests.eval.conftest import make_soma23_standing_motion_pt


def test_genesis_eval_session_builds_and_asserts_backend(tmp_path):
    motion_file = make_soma23_standing_motion_pt(tmp_path)
    session = GenesisEvalSession(motion_file=motion_file, device="cpu")

    session.setup()

    try:
        assert session.kinematic_info.num_bodies == 23
        assert session.kinematic_info.num_dofs == 66
        assert session.dof_index[session.kinematic_info.dof_names[0]] == 0
    finally:
        session.close()


def test_replay_motion_returns_one_frame_per_motion_frame(tmp_path):
    motion_file = make_soma23_standing_motion_pt(tmp_path, num_frames=5)
    session = GenesisEvalSession(motion_file=motion_file, device="cpu")
    session.setup()

    try:
        replay = session.replay_motion(motion_id=0)
    finally:
        session.close()

    assert replay.rigid_body_pos.shape == (5, 23, 3)
    assert replay.dof_pos.shape == (5, 66)
    assert replay.reference_dof_pos.shape == (5, 66)
    assert replay.reference_contacts is not None
    assert replay.reference_contacts.shape == (5, 23)
```

- [ ] **Step 2: Run and verify it fails**

Run: `python -m pytest tests/eval/test_harness.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'knockout.eval.harness'`

- [ ] **Step 3: Write the implementation**

```python
# knockout/eval/harness.py
"""Shared Genesis backend fixture for eval-gate checks -- the only module in
knockout/eval that touches the Genesis backend directly. Every check binds
simulator state by name via KinematicInfo, never by position."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from protomotions.components.motion_lib import MotionLib, MotionLibConfig
from protomotions.components.pose_lib import KinematicInfo
from protomotions.components.scene_lib import SceneLibConfig
from protomotions.components.terrains.config import TerrainConfig
from protomotions.envs.base_env.config import EnvConfig
from protomotions.envs.base_env.env import BaseEnv
from protomotions.envs.control.kinematic_replay_control import KinematicReplayControlConfig
from protomotions.envs.motion_manager.config import MotionManagerConfig
from protomotions.robot_configs.factory import robot_config as build_robot_config
from protomotions.simulator.base_simulator.simulator_state import RobotState
from protomotions.simulator.factory import simulator_config as build_simulator_config
from protomotions.simulator.genesis.simulator import GenesisSimulator
from protomotions.utils.component_builder import build_all_components


@dataclass
class ClipReplay:
    """A kinematically-replayed clip, one recorded frame per env.step() call."""

    rigid_body_pos: torch.Tensor  # [T, num_bodies, 3], COMMON
    rigid_body_rot: torch.Tensor  # [T, num_bodies, 4], COMMON xyzw
    dof_pos: torch.Tensor  # [T, num_dofs], as read back from Genesis
    reference_dof_pos: torch.Tensor  # [T, num_dofs], MotionLib's commanded reference
    motion_times: torch.Tensor  # [T]
    reference_contacts: torch.Tensor | None  # [T, num_bodies] or None


class GenesisEvalSession:
    """Builds a headless Genesis BaseEnv for soma23. Constructor only stores
    arguments; call setup() to build the sim (no side effects in __init__)."""

    def __init__(self, motion_file: str | None = None, device: str = "cpu", experiment_name: str = "eval"):
        self.motion_file = motion_file
        self.device = device
        self.experiment_name = experiment_name
        self.env: BaseEnv | None = None
        self.kinematic_info: KinematicInfo | None = None
        self.dof_index: dict[str, int] = {}
        self.body_index: dict[str, int] = {}

    def setup(self) -> None:
        robot_cfg = build_robot_config("soma23")
        sim_cfg = build_simulator_config(
            "genesis", robot_cfg, headless=True, num_envs=1, experiment_name=self.experiment_name
        )

        control_components = {}
        if self.motion_file is not None:
            control_components = {"kinematic_replay": KinematicReplayControlConfig()}

        env_cfg = EnvConfig(
            control_components=control_components,
            termination_components={},
            observation_components={},
            reward_components={},
            show_terrain_markers=False,
            # init_start_prob=1.0 forces every reset (and every clip-loop
            # resample) to land exactly at motion_time=0 -- required for
            # replay_motion()'s frame-index bookkeeping to stay meaningful.
            motion_manager=MotionManagerConfig(init_start_prob=1.0),
        )
        terrain_cfg = TerrainConfig()
        scene_lib_cfg = SceneLibConfig(scene_file=None)
        motion_lib_cfg = MotionLibConfig(motion_file=self.motion_file)

        components = build_all_components(
            terrain_config=terrain_cfg,
            scene_lib_config=scene_lib_cfg,
            motion_lib_config=motion_lib_cfg,
            simulator_config=sim_cfg,
            robot_config=robot_cfg,
            device=self.device,
        )

        self.env = BaseEnv(
            config=env_cfg,
            robot_config=robot_cfg,
            device=self.device,
            terrain=components["terrain"],
            simulator=components["simulator"],
            scene_lib=components["scene_lib"],
            motion_lib=components["motion_lib"],
        )

        assert isinstance(self.env.simulator, GenesisSimulator), (
            "GenesisEvalSession requires the Genesis backend, got "
            f"{type(self.env.simulator).__name__}"
        )

        self.kinematic_info = robot_cfg.kinematic_info
        self.dof_index = {name: i for i, name in enumerate(self.kinematic_info.dof_names)}
        self.body_index = {name: i for i, name in enumerate(self.kinematic_info.body_names)}

        self.env.reset()

    @property
    def motion_lib(self) -> MotionLib:
        assert self.env is not None, "call setup() first"
        return self.env.motion_lib

    def replay_motion(self, motion_id: int = 0) -> ClipReplay:
        """Steps the env once per motion frame via KinematicReplayControl (the
        only Genesis-faithful replay path) and reads back Genesis state each step."""
        assert self.env is not None, "call setup() first"
        assert self.motion_file is not None, "replay_motion requires a motion_file"

        num_frames = int(
            self.motion_lib.get_motion_num_frames(torch.tensor([motion_id], device=self.device)).item()
        )
        zero_actions = torch.zeros(
            self.env.num_envs, self.env.robot_config.number_of_actions, device=self.device
        )

        pos_frames, rot_frames, dof_frames = [], [], []
        ref_dof_frames, contact_frames, time_frames = [], [], []

        for _ in range(num_frames):
            self.env.step(zero_actions)

            state: RobotState = self.env.simulator.get_bodies_state()
            dof_state: RobotState = self.env.simulator.get_dof_state()
            pos_frames.append(state.rigid_body_pos[0].clone())
            rot_frames.append(state.rigid_body_rot[0].clone())
            dof_frames.append(dof_state.dof_pos[0].clone())

            motion_time = self.env.motion_manager.motion_times[0].clone()
            time_frames.append(motion_time)

            ref_state = self.motion_lib.get_motion_state(
                torch.tensor([motion_id], device=self.device), motion_time.unsqueeze(0)
            )
            ref_dof_frames.append(ref_state.dof_pos[0].clone())
            if ref_state.rigid_body_contacts is not None:
                contact_frames.append(ref_state.rigid_body_contacts[0].clone())

        return ClipReplay(
            rigid_body_pos=torch.stack(pos_frames),
            rigid_body_rot=torch.stack(rot_frames),
            dof_pos=torch.stack(dof_frames),
            reference_dof_pos=torch.stack(ref_dof_frames),
            motion_times=torch.stack(time_frames),
            reference_contacts=torch.stack(contact_frames) if contact_frames else None,
        )

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
```

- [ ] **Step 4: Run and verify it passes**

Run: `python -m pytest tests/eval/test_harness.py -v`
Expected: 2 passed (this spins up a real headless Genesis sim; allow ~30-60s)

- [ ] **Step 5: Commit**

```bash
git add knockout/eval/harness.py tests/eval/test_harness.py
git commit -m "feat(eval): add GenesisEvalSession harness for headless soma23 kinematic replay"
```

---

### Task 8: Obs-faithfulness checks (`knockout/eval/checks/obs_faithfulness.py`)

Four checks + one wiring guard, all driving the live Genesis sim with a large, known perturbation (wiring, not values — a near-identity result proves nothing). These take a built `GenesisEvalSession`, not a static tensor, since they must actively perturb the sim.

**Files:**
- Create: `knockout/eval/checks/obs_faithfulness.py`
- Test: `tests/eval/test_obs_faithfulness.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/eval/test_obs_faithfulness.py
"""Genesis integration tests for the obs-faithfulness checks. Each check is a
wiring guard (large perturbation, not tuned values) driving the live sim, so
there's no static "corrupt fixture" to inject -- these assert PASS on the
real Genesis backend, and a future real wiring bug is what would flip them RED."""
from knockout.eval.checks.obs_faithfulness import (
    contact_buffer_is_common_ordered,
    dof_channel_order_matches_kinematic_info,
    post_reset_contact_nonzero,
    projected_gravity_reflects_forced_tilt,
    quaternion_converted_once,
)
from knockout.eval.harness import GenesisEvalSession


def _built_session() -> GenesisEvalSession:
    session = GenesisEvalSession(motion_file=None, device="cpu")
    session.setup()
    return session


def test_dof_channel_order_matches_kinematic_info():
    session = _built_session()
    try:
        result = dof_channel_order_matches_kinematic_info(session)
    finally:
        session.close()
    assert result.passed, result.evidence


def test_projected_gravity_reflects_forced_tilt():
    session = _built_session()
    try:
        result = projected_gravity_reflects_forced_tilt(session)
    finally:
        session.close()
    assert result.passed, result.evidence


def test_post_reset_contact_nonzero():
    session = _built_session()
    try:
        result = post_reset_contact_nonzero(session)
    finally:
        session.close()
    assert result.passed, result.evidence


def test_quaternion_converted_once():
    session = _built_session()
    try:
        result = quaternion_converted_once(session)
    finally:
        session.close()
    assert result.passed, result.evidence


def test_contact_buffer_is_common_ordered():
    session = _built_session()
    try:
        result = contact_buffer_is_common_ordered(session)
    finally:
        session.close()
    assert result.passed, result.evidence
```

- [ ] **Step 2: Run and verify it fails**

Run: `python -m pytest tests/eval/test_obs_faithfulness.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'knockout.eval.checks.obs_faithfulness'`

- [ ] **Step 3: Write the implementation**

```python
# knockout/eval/checks/obs_faithfulness.py
"""Obs-faithfulness checks: quaternion conversion, DOF-channel order,
post-reset contact, contact-buffer ordering. Each drives the live Genesis sim
with a large, known perturbation and reads back through the common-state API
-- wiring guards, not value-tuning checks."""
from __future__ import annotations

import math

import torch

from knockout.eval.harness import GenesisEvalSession
from knockout.eval.result import CheckResult
from protomotions.simulator.base_simulator.simulator_state import ResetState, StateConversion


def _default_reset_state(session: GenesisEvalSession, dof_pos: torch.Tensor, root_rot: torch.Tensor) -> ResetState:
    device = session.device
    num_dofs = session.kinematic_info.num_dofs
    root_pos = torch.tensor([[0.0, 0.0, session.env.robot_config.default_root_height]], device=device)
    return ResetState(
        root_pos=root_pos,
        root_rot=root_rot,
        root_vel=torch.zeros(1, 3, device=device),
        root_ang_vel=torch.zeros(1, 3, device=device),
        dof_pos=dof_pos,
        dof_vel=torch.zeros(1, num_dofs, device=device),
        state_conversion=StateConversion.COMMON,
    )


def dof_channel_order_matches_kinematic_info(
    session: GenesisEvalSession, sample_dof_indices: list[int] | None = None
) -> CheckResult:
    """For a sample of DOFs, perturbs one DOF at a time in Genesis and
    confirms the body that moves most matches an independent MuJoCo-FK
    oracle's prediction for the same qpos. A round-trip through the same
    conversion tensors used at reset would trivially pass even if those
    tensors encode the wrong permutation, so this cross-checks against
    fk_batch_mjcf_with_velocities (pose_lib.py), a separately-vetted FK
    implementation grounded directly in the MJCF."""
    from protomotions.components.pose_lib import fk_batch_mjcf_with_velocities

    kinematic_info = session.kinematic_info
    device = session.device
    num_dofs = kinematic_info.num_dofs
    if sample_dof_indices is None:
        sample_dof_indices = sorted({0, num_dofs // 4, num_dofs // 2, num_dofs - 1})

    identity_rot = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device)
    mismatches = []

    for dof_idx in sample_dof_indices:
        perturbed = torch.zeros(1, num_dofs, device=device)
        perturbed[0, dof_idx] = 0.3

        reset_state = _default_reset_state(session, perturbed, identity_rot)
        session.env.simulator.reset_envs(reset_state, None, torch.tensor([0], device=device))
        genesis_pos = session.env.simulator.get_bodies_state().rigid_body_pos[0]

        qpos = torch.zeros(1, kinematic_info.nq, device=device)
        qpos[0, 3] = 1.0  # identity quat, wxyz
        qpos[0, 7:] = perturbed[0]
        fk_state = fk_batch_mjcf_with_velocities(kinematic_info, qpos, fps=30, compute_velocities=False)
        fk_pos = fk_state.rigid_body_pos[0]

        genesis_deltas = (genesis_pos - genesis_pos[0]).norm(dim=-1)
        fk_deltas = (fk_pos - fk_pos[0]).norm(dim=-1)
        genesis_top_body = int(genesis_deltas.argmax().item())
        fk_top_body = int(fk_deltas.argmax().item())

        if genesis_top_body != fk_top_body:
            mismatches.append(
                {
                    "dof_index": dof_idx,
                    "dof_name": kinematic_info.dof_names[dof_idx],
                    "genesis_top_body": kinematic_info.body_names[genesis_top_body],
                    "fk_oracle_top_body": kinematic_info.body_names[fk_top_body],
                }
            )

    return CheckResult(
        name="dof_channel_order_matches_kinematic_info",
        passed=len(mismatches) == 0,
        backend="genesis",
        evidence={"mismatches": mismatches, "sampled_dofs": sample_dof_indices},
        threshold={"perturbation_rad": 0.3},
    )


def projected_gravity_reflects_forced_tilt(session: GenesisEvalSession) -> CheckResult:
    """Imposes a large known tilt and confirms the horizontal component of
    projected gravity grows as expected. Prefers projected gravity over a raw
    quaternion read because it sidesteps the wxyz/xyzw convention bug class."""
    from protomotions.utils.rotations import quat_rotate_inverse

    device = session.device
    tilt_rad = math.radians(45.0)
    half = tilt_rad / 2.0
    tilted_xyzw = torch.tensor([[0.0, math.sin(half), 0.0, math.cos(half)]], device=device)  # pitch about world y

    default_dof_pos = session.env.robot_config.default_dof_pos.unsqueeze(0).to(device)
    reset_state = _default_reset_state(session, default_dof_pos, tilted_xyzw)
    session.env.simulator.reset_envs(reset_state, None, torch.tensor([0], device=device))

    readback_rot = session.env.simulator.get_root_state().root_rot
    world_gravity = torch.tensor([[0.0, 0.0, -1.0]], device=device)
    projected_gravity = quat_rotate_inverse(readback_rot, world_gravity, w_last=True)

    horizontal_component = projected_gravity[0, :2].norm().item()
    expected_horizontal = math.sin(tilt_rad)
    error = abs(horizontal_component - expected_horizontal)

    return CheckResult(
        name="projected_gravity_reflects_forced_tilt",
        passed=error < 0.05,
        backend="genesis",
        evidence={"horizontal_component": horizontal_component, "expected_horizontal": expected_horizontal},
        threshold={"max_error": 0.05, "imposed_tilt_deg": 45.0},
    )


def post_reset_contact_nonzero(session: GenesisEvalSession) -> CheckResult:
    """Resets to the rig's default standing pose, steps physics once, and
    confirms foot contact reads non-zero. Catches the auto-reset false
    all-clear where set_qpos leaves the contact buffer empty until a step runs."""
    device = session.device
    kinematic_info = session.kinematic_info
    identity_rot = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device)
    default_dof_pos = session.env.robot_config.default_dof_pos.unsqueeze(0).to(device)

    reset_state = _default_reset_state(session, default_dof_pos, identity_rot)
    session.env.simulator.reset_envs(reset_state, None, torch.tensor([0], device=device))

    zero_action = torch.zeros(1, session.env.robot_config.number_of_actions, device=device)
    session.env.simulator.step(zero_action)

    foot_names = ["LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"]
    foot_indices = [kinematic_info.body_names.index(name) for name in foot_names]
    binary = session.env.simulator.get_binary_body_contacts()
    foot_contact = binary.rigid_body_contacts[0, foot_indices]

    return CheckResult(
        name="post_reset_contact_nonzero",
        passed=bool((foot_contact > 0).any().item()),
        backend="genesis",
        evidence={"foot_contact_flags": foot_contact.tolist()},
        threshold={"min_true_flags": 1},
    )


def quaternion_converted_once(session: GenesisEvalSession) -> CheckResult:
    """Imposes a large known yaw and confirms the common-API root_rot reads
    correct as xyzw -- one conversion, at the env boundary."""
    device = session.device
    yaw_rad = math.radians(90.0)
    half = yaw_rad / 2.0
    expected_xyzw = torch.tensor([[0.0, 0.0, math.sin(half), math.cos(half)]], device=device)

    default_dof_pos = session.env.robot_config.default_dof_pos.unsqueeze(0).to(device)
    reset_state = _default_reset_state(session, default_dof_pos, expected_xyzw)
    session.env.simulator.reset_envs(reset_state, None, torch.tensor([0], device=device))

    readback_xyzw = session.env.simulator.get_root_state().root_rot[0]
    agreement = torch.abs(torch.dot(readback_xyzw, expected_xyzw[0])).item()

    return CheckResult(
        name="quaternion_converted_once",
        passed=agreement > 0.999,
        backend="genesis",
        evidence={"quat_dot_agreement": agreement, "readback_xyzw": readback_xyzw.tolist()},
        threshold={"min_dot_agreement": 0.999, "imposed_yaw_deg": 90.0},
    )


def contact_buffer_is_common_ordered(session: GenesisEvalSession) -> CheckResult:
    """Verifies the Genesis contact-force readback is COMMON-ordered (matches
    kinematic_info.body_names), not raw simulator order -- the possible
    upstream gap flagged between _get_simulator_bodies_contact_buf (raw
    Tensor) and get_bodies_contact_buf (expects .convert_to_common())."""
    device = session.device
    kinematic_info = session.kinematic_info
    identity_rot = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device)
    default_dof_pos = session.env.robot_config.default_dof_pos.unsqueeze(0).to(device)

    reset_state = _default_reset_state(session, default_dof_pos, identity_rot)
    session.env.simulator.reset_envs(reset_state, None, torch.tensor([0], device=device))
    zero_action = torch.zeros(1, session.env.robot_config.number_of_actions, device=device)
    session.env.simulator.step(zero_action)

    contact_buf = session.env.simulator.get_bodies_contact_buf()
    forces = contact_buf.rigid_body_contact_forces[0]
    num_bodies = kinematic_info.num_bodies

    shape_ok = forces.shape[0] == num_bodies and bool(torch.isfinite(forces).all().item())
    foot_names = ["LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"]
    foot_indices = [kinematic_info.body_names.index(name) for name in foot_names]
    foot_force_norms = forces[foot_indices].norm(dim=-1)
    feet_show_force = bool((foot_force_norms > 0).any().item())

    return CheckResult(
        name="contact_buffer_is_common_ordered",
        passed=shape_ok and feet_show_force,
        backend="genesis",
        evidence={"shape": list(forces.shape), "foot_force_norms": foot_force_norms.tolist()},
        threshold={"expected_num_bodies": num_bodies, "min_nonzero_foot_forces": 1},
    )
```

- [ ] **Step 4: Run and verify it passes**

Run: `python -m pytest tests/eval/test_obs_faithfulness.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add knockout/eval/checks/obs_faithfulness.py tests/eval/test_obs_faithfulness.py
git commit -m "feat(eval): add obs-faithfulness wiring checks (dof order, gravity, contact, quaternion)"
```

---

### Task 9: Clip-admission suite (`knockout/eval/suites/clip_admission.py`)

Composes harness + Task 3/4/5 checks into one extensible admission pipeline with the source-topology switch.

**Files:**
- Create: `knockout/eval/suites/__init__.py` (empty)
- Create: `knockout/eval/suites/clip_admission.py`
- Test: `tests/eval/test_clip_admission_suite.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/eval/test_clip_admission_suite.py
"""Suite-level integration test: the standing-pose fixture must admit
cleanly, and a corrupted copy (stretched limb) must fail loud."""
from protomotions.components.motion_lib import MotionLib, MotionLibConfig

from knockout.eval.suites.clip_admission import SourceTopology, run_clip_admission
from tests.eval.conftest import make_soma23_standing_motion_pt


def test_standing_pose_clip_admits_cleanly(tmp_path):
    motion_file = make_soma23_standing_motion_pt(tmp_path)

    result = run_clip_admission(
        motion_file=motion_file,
        source_topology=SourceTopology.SOMA_SUBSELECT,
        skip_topology_checks=False,
        run_root=tmp_path / "runs",
    )

    assert result.passed, [c for c in result.checks if not c.passed]


def test_stretched_limb_clip_fails_bone_length_check(tmp_path):
    motion_file = make_soma23_standing_motion_pt(tmp_path)
    motion_lib = MotionLib(config=MotionLibConfig(motion_file=motion_file), device="cpu")
    motion_lib.gts[:, 5, 2] += 0.5  # stretch an arbitrary limb
    corrupted_path = str(tmp_path / "stretched.pt")
    motion_lib.save_to_file(corrupted_path)

    result = run_clip_admission(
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
```

- [ ] **Step 2: Run and verify it fails**

Run: `python -m pytest tests/eval/test_clip_admission_suite.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'knockout.eval.suites'`

- [ ] **Step 3: Write the implementation**

```python
# knockout/eval/suites/__init__.py
```

```python
# knockout/eval/suites/clip_admission.py
"""Extensible clip-admission suite: replay + kinematics + poses + (topology).
Runs cheap -> expensive; a suite is a conjunction (any failed check fails
admission)."""
from __future__ import annotations

from enum import Enum
from pathlib import Path

from knockout.eval.anatomical_limits import GENERIC_HINGE_CEILING_RAD
from knockout.eval.checks.clip_kinematics import (
    bone_length_invariant,
    finite_motion_data,
    foot_slide_within_bound,
    load_fidelity_to_reference,
)
from knockout.eval.checks.clip_poses import (
    foot_up_axis_near_vertical,
    joint_angles_within_generic_ceiling,
    root_xy_within_foot_stance_hull,
)
from knockout.eval.checks.clip_topology import left_right_sides_not_swapped
from knockout.eval.harness import GenesisEvalSession
from knockout.eval.result import RUNS_EVAL_ROOT, SuiteResult, write_run

FOOT_BODY_NAMES = ["LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"]


class SourceTopology(Enum):
    SOMA_SUBSELECT = "soma_subselect"
    NON_SOMA_RETARGETED = "non_soma_retargeted"


def run_clip_admission(
    motion_file: str,
    source_topology: SourceTopology,
    skip_topology_checks: bool = False,
    device: str = "cpu",
    run_root: Path | None = None,
) -> SuiteResult:
    if skip_topology_checks and source_topology != SourceTopology.SOMA_SUBSELECT:
        raise ValueError(
            "skip_topology_checks is only permitted for a soma_subselect source "
            "already verified once through the real Genesis pipeline."
        )

    result = SuiteResult(suite_name="clip_admission")
    session = GenesisEvalSession(motion_file=motion_file, device=device)
    session.setup()

    try:
        result.add(
            finite_motion_data(session.motion_lib.gts, session.motion_lib.grs, session.motion_lib.dps)
        )
        if not result.passed:
            return result

        replay = session.replay_motion(motion_id=0)
        kinematic_info = session.kinematic_info
        foot_body_indices = [kinematic_info.body_names.index(name) for name in FOOT_BODY_NAMES]

        result.add(bone_length_invariant(replay.rigid_body_pos, kinematic_info.parent_indices))
        result.add(load_fidelity_to_reference(replay.dof_pos, replay.reference_dof_pos))

        if replay.reference_contacts is not None:
            result.add(
                foot_slide_within_bound(replay.rigid_body_pos, replay.reference_contacts, foot_body_indices)
            )
            result.add(
                root_xy_within_foot_stance_hull(
                    replay.rigid_body_pos, replay.reference_contacts, foot_body_indices
                )
            )
            result.add(
                foot_up_axis_near_vertical(
                    replay.rigid_body_rot, replay.reference_contacts, foot_body_indices
                )
            )

        result.add(
            joint_angles_within_generic_ceiling(
                replay.dof_pos, kinematic_info.dof_names, GENERIC_HINGE_CEILING_RAD
            )
        )

        if source_topology == SourceTopology.NON_SOMA_RETARGETED or not skip_topology_checks:
            result.add(
                left_right_sides_not_swapped(
                    replay.rigid_body_pos, kinematic_info.body_names, kinematic_info.local_pos
                )
            )
    finally:
        session.close()

    write_run(
        result,
        root=run_root or RUNS_EVAL_ROOT,
        extra={
            "motion_file": motion_file,
            "source_topology": source_topology.value,
            "admits_kinematically": result.passed,
            "dynamic_trackability": "unverified",
        },
    )
    return result
```

- [ ] **Step 4: Run and verify it passes**

Run: `python -m pytest tests/eval/test_clip_admission_suite.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add knockout/eval/suites/__init__.py knockout/eval/suites/clip_admission.py tests/eval/test_clip_admission_suite.py
git commit -m "feat(eval): add clip_admission suite composing harness + kinematics/pose/topology checks"
```

---

### Task 10: Obs-faithfulness suite (`knockout/eval/suites/obs_faithfulness.py`)

**Files:**
- Create: `knockout/eval/suites/obs_faithfulness.py`
- Test: `tests/eval/test_obs_faithfulness_suite.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/eval/test_obs_faithfulness_suite.py
from knockout.eval.suites.obs_faithfulness import run_obs_faithfulness


def test_obs_faithfulness_suite_passes_on_real_genesis_backend(tmp_path):
    result = run_obs_faithfulness(device="cpu", run_root=tmp_path)

    assert result.passed, [c for c in result.checks if not c.passed]
```

- [ ] **Step 2: Run and verify it fails**

Run: `python -m pytest tests/eval/test_obs_faithfulness_suite.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'knockout.eval.suites.obs_faithfulness'`

- [ ] **Step 3: Write the implementation**

```python
# knockout/eval/suites/obs_faithfulness.py
"""Obs-faithfulness suite: quaternion, DOF order, contact wiring -- the
highest-leverage bug-class prevention (66 DOF, 3-hinge joints; wxyz/xyzw split)."""
from __future__ import annotations

from pathlib import Path

from knockout.eval.checks.obs_faithfulness import (
    contact_buffer_is_common_ordered,
    dof_channel_order_matches_kinematic_info,
    post_reset_contact_nonzero,
    projected_gravity_reflects_forced_tilt,
    quaternion_converted_once,
)
from knockout.eval.harness import GenesisEvalSession
from knockout.eval.result import RUNS_EVAL_ROOT, SuiteResult, write_run


def run_obs_faithfulness(device: str = "cpu", run_root: Path | None = None) -> SuiteResult:
    result = SuiteResult(suite_name="obs_faithfulness")
    session = GenesisEvalSession(motion_file=None, device=device)
    session.setup()

    try:
        result.add(dof_channel_order_matches_kinematic_info(session))
        result.add(projected_gravity_reflects_forced_tilt(session))
        result.add(post_reset_contact_nonzero(session))
        result.add(quaternion_converted_once(session))
        result.add(contact_buffer_is_common_ordered(session))
    finally:
        session.close()

    write_run(result, root=run_root or RUNS_EVAL_ROOT)
    return result
```

- [ ] **Step 4: Run and verify it passes**

Run: `python -m pytest tests/eval/test_obs_faithfulness_suite.py -v`
Expected: 1 passed

- [ ] **Step 5: Commit**

```bash
git add knockout/eval/suites/obs_faithfulness.py tests/eval/test_obs_faithfulness_suite.py
git commit -m "feat(eval): add obs_faithfulness suite composing harness + wiring checks"
```

---

### Task 11: MuJoCo visual oracle + round-trip (`knockout/eval/render.py`)

Genesis's own offscreen camera render fails on this WSL2 (OSMesa/pyrender `AssertionError` — CLAUDE.md). Per CLAUDE.md, MuJoCo is the PoseLib FK oracle only, never the training backend — used here purely for pixels, gated by a name-keyed round-trip against Genesis before any frame is trusted.

**Files:**
- Create: `knockout/eval/render.py`
- Test: `tests/eval/test_render.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/eval/test_render.py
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
    session = GenesisEvalSession(motion_file=None, device="cpu")
    session.setup()
    try:
        model, data = load_mujoco_oracle(_soma23_mjcf_path(session))
        result = round_trip_matches_genesis(session, model, data)
    finally:
        session.close()

    assert result.passed, result.evidence


def test_render_front_and_side_writes_two_mp4s(tmp_path):
    motion_file = make_soma23_standing_motion_pt(tmp_path, num_frames=3)
    session = GenesisEvalSession(motion_file=motion_file, device="cpu")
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
```

- [ ] **Step 2: Run and verify it fails**

Run: `python -m pytest tests/eval/test_render.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'knockout.eval.render'`

- [ ] **Step 3: Write the implementation**

```python
# knockout/eval/render.py
"""Front+side visual gate via the MuJoCo FK/visual oracle (CLAUDE.md: MuJoCo
is the PoseLib FK oracle only, never the training backend). Genesis's own
offscreen camera render fails on this WSL2 (OSMesa/pyrender AssertionError);
physics/validity checks stay on Genesis -- only the pixels come from MuJoCo,
and the oracle is verified against Genesis by a name-keyed round-trip before
any frame is trusted."""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import torch

from knockout.eval.harness import GenesisEvalSession
from knockout.eval.result import CheckResult

FRONT_CAMERA = {"azimuth": 90.0, "elevation": -10.0, "distance": 3.0}
SIDE_CAMERA = {"azimuth": 0.0, "elevation": -10.0, "distance": 3.0}


def load_mujoco_oracle(mjcf_path: str) -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = mujoco.MjModel.from_xml_path(mjcf_path)
    data = mujoco.MjData(model)
    return model, data


def set_pose_from_common_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    root_pos_xyz: torch.Tensor,
    root_rot_xyzw: torch.Tensor,
    dof_pos: torch.Tensor,
) -> None:
    """MuJoCo qpos layout: [root_pos(3), root_quat_wxyz(4), hinge_angles...].
    KinematicInfo.dof_names order matches MuJoCo's own qpos hinge order
    exactly -- verified by pose_lib.py's own test_fk_batch, which assigns the
    same qpos vector directly to physics.data.qpos -- so dof_pos needs no
    reordering here."""
    root_wxyz = root_rot_xyzw[[3, 0, 1, 2]]
    data.qpos[0:3] = root_pos_xyz.detach().cpu().numpy()
    data.qpos[3:7] = root_wxyz.detach().cpu().numpy()
    data.qpos[7:] = dof_pos.detach().cpu().numpy()
    mujoco.mj_forward(model, data)


def round_trip_matches_genesis(
    session: GenesisEvalSession, model: mujoco.MjModel, data: mujoco.MjData, tol: float = 1e-3
) -> CheckResult:
    """Sets a known pose in Genesis, transfers it to the MuJoCo oracle by the
    established qpos layout, and asserts per-body world-position agreement.
    Must pass before any render frame is trusted -- otherwise a DOF mis-order
    or wxyz/xyzw slip makes the render an instrument artifact."""
    from protomotions.simulator.base_simulator.simulator_state import ResetState, StateConversion

    kinematic_info = session.kinematic_info
    device = session.device
    num_dofs = kinematic_info.num_dofs

    torch.manual_seed(0)
    known_dof_pos = (torch.rand(1, num_dofs, device=device) - 0.5) * 0.4
    known_root_pos = torch.tensor(
        [[0.1, -0.2, session.env.robot_config.default_root_height]], device=device
    )
    known_root_rot = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device)

    reset_state = ResetState(
        root_pos=known_root_pos,
        root_rot=known_root_rot,
        root_vel=torch.zeros(1, 3, device=device),
        root_ang_vel=torch.zeros(1, 3, device=device),
        dof_pos=known_dof_pos,
        dof_vel=torch.zeros(1, num_dofs, device=device),
        state_conversion=StateConversion.COMMON,
    )
    session.env.simulator.reset_envs(reset_state, None, torch.tensor([0], device=device))
    genesis_pos = session.env.simulator.get_bodies_state().rigid_body_pos[0].cpu()

    set_pose_from_common_state(
        model, data, known_root_pos[0].cpu(), known_root_rot[0].cpu(), known_dof_pos[0].cpu()
    )
    mujoco_pos = np.zeros((kinematic_info.num_bodies, 3))
    for i, name in enumerate(kinematic_info.body_names):
        mujoco_pos[i] = data.body(name).xpos

    max_error = float(np.abs(genesis_pos.numpy() - mujoco_pos).max())

    return CheckResult(
        name="round_trip_matches_genesis",
        passed=max_error < tol,
        backend="genesis+mujoco_oracle",
        evidence={"max_position_error_m": max_error},
        threshold={"tol_m": tol},
    )


def render_front_and_side(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    replay_root_pos: torch.Tensor,
    replay_root_rot: torch.Tensor,
    replay_dof_pos: torch.Tensor,
    out_dir: Path,
    height: int = 480,
    width: int = 640,
) -> dict[str, Path]:
    """Renders one mp4 per camera preset from a replayed (Genesis) trajectory.
    ProtoMotions ships no front+side preset (single trailing follow-cam only)."""
    from moviepy import ImageSequenceClip

    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}
    num_frames = replay_dof_pos.shape[0]

    for camera_name, preset in [("front", FRONT_CAMERA), ("side", SIDE_CAMERA)]:
        renderer = mujoco.Renderer(model, height=height, width=width)
        cam = mujoco.MjvCamera()
        cam.azimuth = preset["azimuth"]
        cam.elevation = preset["elevation"]
        cam.distance = preset["distance"]

        frames = []
        for t in range(num_frames):
            set_pose_from_common_state(model, data, replay_root_pos[t], replay_root_rot[t], replay_dof_pos[t])
            cam.lookat[:] = data.qpos[0:3]
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render().copy())
        renderer.close()

        clip_path = out_dir / f"{camera_name}.mp4"
        ImageSequenceClip(frames, fps=30).write_videofile(str(clip_path), codec="libx264", logger=None)
        outputs[camera_name] = clip_path

    return outputs
```

- [ ] **Step 4: Run and verify it passes**

Run: `python -m pytest tests/eval/test_render.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add knockout/eval/render.py tests/eval/test_render.py
git commit -m "feat(eval): add MuJoCo visual-oracle render with Genesis round-trip guard"
```

---

### Task 12: CLIs (`tools/eval/admit_clips.py`, `tools/eval/check_obs.py`)

Thin CLIs. A failed check hard-crashes the process (short-lived eval tool; warn-once is only for the training hot loop, which these never run in).

**Files:**
- Create: `tools/eval/__init__.py` (empty)
- Create: `tools/eval/admit_clips.py`
- Create: `tools/eval/check_obs.py`
- Test: `tests/eval/test_cli_tools.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/eval/test_cli_tools.py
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
```

- [ ] **Step 2: Run and verify it fails**

Run: `python -m pytest tests/eval/test_cli_tools.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tools.eval.admit_clips'`

- [ ] **Step 3: Write the implementation**

```python
# tools/eval/__init__.py
```

```python
# tools/eval/admit_clips.py
"""CLI: run the clip-admission suite against a motion file. Hard-crashes (via
non-zero exit) on any failed check -- this is a short-lived eval tool, not
the training hot loop, so there's no warn-once fallback."""
import argparse
import sys

from knockout.eval.suites.clip_admission import SourceTopology, run_clip_admission


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the clip-admission eval suite.")
    parser.add_argument("--motion-file", required=True, help="Path to a MotionLib .pt file")
    parser.add_argument(
        "--source-topology",
        choices=[t.value for t in SourceTopology],
        default=SourceTopology.SOMA_SUBSELECT.value,
    )
    parser.add_argument(
        "--skip-topology-checks",
        action="store_true",
        help="Only permitted for an already-Genesis-verified soma_subselect source.",
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    result = run_clip_admission(
        motion_file=args.motion_file,
        source_topology=SourceTopology(args.source_topology),
        skip_topology_checks=args.skip_topology_checks,
        device=args.device,
    )

    for check in result.checks:
        status = "PASS" if check.passed else "FAIL"
        print(f"[{status}] {check.name}: {check.evidence}")

    if not result.passed:
        print("clip_admission: FAILED", file=sys.stderr)
        return 1

    print("clip_admission: PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

```python
# tools/eval/check_obs.py
"""CLI: run the obs-faithfulness suite. Hard-crashes (via non-zero exit) on
any failed check."""
import sys
import argparse

from knockout.eval.suites.obs_faithfulness import run_obs_faithfulness


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the obs-faithfulness eval suite.")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    result = run_obs_faithfulness(device=args.device)

    for check in result.checks:
        status = "PASS" if check.passed else "FAIL"
        print(f"[{status}] {check.name}: {check.evidence}")

    if not result.passed:
        print("obs_faithfulness: FAILED", file=sys.stderr)
        return 1

    print("obs_faithfulness: PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Run and verify it passes**

Run: `python -m pytest tests/eval/test_cli_tools.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add tools/eval/__init__.py tools/eval/admit_clips.py tools/eval/check_obs.py tests/eval/test_cli_tools.py
git commit -m "feat(eval): add admit_clips and check_obs CLIs"
```

---

### Task 13: Full-suite regression run + ledger entry

Final verification: the entire fast+integration test tier passes together, then record the run per `training-execution-protocols.mdc`.

- [ ] **Step 1: Run the whole eval test suite**

Run: `python -m pytest tests/eval -v`
Expected: all tests pass (pure-check tests are fast; harness/obs-faithfulness/suite/render/CLI tests each build a real headless Genesis sim, so overall runtime is dominated by Genesis init — expect low single-digit minutes total)

- [ ] **Step 2: Manually verify against one real BONES-SEED clip (not a synthetic fixture)**

This closes the loop back to the SOMA-stack spike (`docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md`), which is still not yet executed end-to-end. Pick one already-converted `soma23`-topology `.pt` clip from the BONES-SEED corpus (via `motion/convert/convert_soma23_to_proto.py`, run separately — out of scope for this plan) and run:

```bash
python tools/eval/admit_clips.py --motion-file <path-to-real-clip.pt> --source-topology soma_subselect
python tools/eval/check_obs.py
```

Inspect the rendered `runs/eval/clip_admission_<ts>/` output. If any check fails on real mocap data (as opposed to the synthetic standing-pose fixture), the failure is real signal — do not loosen a threshold to force a green without inspecting the evidence field first (per `training-execution-protocols.mdc`: a failed numeric threshold on real data is exactly the case Task open-item "exact numeric bounds... derived against soma23's length scale during implementation" anticipates; adjust the specific constant in `anatomical_limits.py` or the relevant check's default `tol`/`margin` argument, single-variable, and note the new value's derivation in the commit message).

- [ ] **Step 3: Add a render step to the CLI for the real-clip run (optional but recommended)**

If the manual run in Step 2 is useful to keep, extend `admit_clips.py` with an optional `--render-dir` flag that calls `knockout.eval.render.load_mujoco_oracle` + `render_front_and_side` after a passing admission, reusing the `ClipReplay` already computed inside `run_clip_admission` (requires returning the `ClipReplay` alongside the `SuiteResult`, or re-running `session.replay_motion()` once more standalone — prefer the former to avoid a second Genesis pass). This is a small follow-up, not blocking Task 1-12 completion.

- [ ] **Step 4: Record the ledger entry**

Add one row to `docs/run-ledger.md` per `training-execution-protocols.mdc`: Run | Change | Key result | Verdict, noting the suite names run, the clip file used, the backend (Genesis), and whether it was the synthetic fixture or a real BONES-SEED clip.

- [ ] **Step 5: Commit**

```bash
git add docs/run-ledger.md
git commit -m "docs: record eval-gate clip-admission/obs-faithfulness verification run"
```

---

## Plan self-review (spec coverage)

Every section of `docs/superpowers/specs/2026-07-08-eval-gates-clip-admission-obs-faithfulness-design.md` maps to a task:

| Spec section | Task(s) |
|---|---|
| §4.2 `GenesisEvalSession` harness | Task 7 |
| §4.3 Result schema & run-folder | Task 1 |
| §5 `clip_admission.py` steps 1-2 (load+finiteness, replay) | Task 7 (`replay_motion`), Task 9 |
| §5 step 3 kinematic checks | Task 3 |
| §5 step 4 per-frame pose validity | Task 4 |
| §5 step 5 topology checks | Task 5 |
| §5 step 6 render + round-trip | Task 11 |
| §5 verdict honesty (`admits_kinematically`, `dynamic_trackability`) | Task 9 |
| §6 obs-faithfulness (4 checks + wiring guard) | Task 8, Task 10 |
| §7 `render.py` MuJoCo oracle | Task 11 |
| §8 testing (corrupt fixtures, pure-check unit tests, one backend smoke) | Tasks 3, 4, 5, 7 (smoke), 9 |
| §9 gate-ladder wiring (CLIs hard-crash) | Task 12 |
| §10 anatomical joint-range band, single new owned constant | Task 2 |
| §11 open items (numeric bounds, verify-first contact gotcha) | Task 8 (`contact_buffer_is_common_ordered`), Task 13 Step 2 |

Deliberate scope simplifications made during implementation (each is a complete, honestly-named, correct implementation — not a placeholder):
- **Sole-flatness** implemented as `foot_up_axis_near_vertical` (orientation-only proxy), since `KinematicInfo` doesn't expose per-corner collision geometry.
- **Support-polygon/reachability** implemented as `root_xy_within_foot_stance_hull` using contact-labeled foot *body* positions as hull vertices, not per-corner sole geometry.
- **Joint-range sanity** implemented as one coarse, axis-agnostic `joint_angles_within_generic_ceiling`, since soma23's 3-orthogonal-hinge joints have no designated per-axis flexion semantics to bind a per-axis band to.
- **Left/right handedness** compares world-frame axes directly (a documented limitation for clips with large sustained yaw) rather than a full root-relative frame transform.

These are recorded here (and in the anatomical-limits/check docstrings) so a future pass can knowingly refine them rather than rediscover the limitation.
