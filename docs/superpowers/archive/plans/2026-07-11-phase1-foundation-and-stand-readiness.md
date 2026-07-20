# Phase 1 Foundation + Mimic Stand Readiness Implementation Plan

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Bake the soma23 left-`_x` sign correction onto disk with digest-bound provenance, route every training/eval MotionLib load through one shared factory that fails closed on uncorrected/unadmitted/double-corrected data, split physical clip admission from stand-membership semantics, and stand up a plain-Mimic experiment launchable at exactly 150 PPO epochs on Genesis.

**Architecture:** A new `knockout/motion/` package owns the on-disk correction, a provenance sidecar, and a shared MotionLib factory/preflight. `configs/robot/soma23.py` becomes the single robot-config home (migrated from the eval harness). `configs/experiment/mimic_stand.py` composes the plain-Mimic recipe verbatim and selects a versioned gate profile (`knockout/eval/gate_profiles.py`); thresholds never live in the experiment. Stage-1 probes and PPO short-probe diagnostics are built as eval components on the real Genesis backend.

**Tech Stack:** Python 3.10, PyTorch 2.5, ProtoMotions (vendored, pinned `d85bc21`, zero edits), Genesis `1.0.0` (GPU-only, WSL2), MuJoCo `>=3.0` (FK/visual oracle only), pytest.

---

## Reading order & ground truth

Every task below is grounded in these verified facts. Do not re-derive them; cite them.

- **`lrs` is the driving field.** `MotionLib.get_motion_state` overwrites `dof_pos` from `local_rigid_body_rot` (`lrs`) via `quat_to_exp_map` whenever `lrs` is populated (`third_party/ProtoMotions/protomotions/components/motion_lib.py:435–455`). `get_motion_state_exact_frame` returns stored `dps` directly (`motion_lib.py:473–497`). Correcting only `dps`/`dvs` is a no-op on the mimic/replay path — `docs/superpowers/specs/2026-07-10-soma23-left-side-dof-sign-bug-findings.md`.
- **The validated fix** negates the 8 left-side `_x` DOF columns on `get_motion_state` output (`knockout/eval/soma23_motion.py:25–58`). The 8 DOFs: `LeftShoulder_x, LeftArm_x, LeftForeArm_x, LeftHand_x, LeftLeg_x, LeftShin_x, LeftFoot_x, LeftToeBase_x`.
- **On-disk equivalent of the runtime fix (provable).** For a normalized quaternion `q=[x,y,z,w]` (xyzw), `quat_to_angle_axis` computes `angle=2*acos(w)` and `axis=[x,y,z]/sin(θ/2)` (`third_party/ProtoMotions/protomotions/utils/rotations.py:570–604`). Negating the vector-x component (`q[...,0] *= -1`) leaves `w` (so `angle`) and `sin(θ/2)=sqrt(x²+y²+z²)` unchanged, yielding `exp_map' = [-exp_map_x, exp_map_y, exp_map_z]` — exactly the runtime patch. So the on-disk correction is: for each of the 8 left-side **bodies**, negate `lrs[:, body_idx, 0]`; and negate the 8 left-`_x` columns of `dps`/`dvs` for the exact-frame path. `lrs` is xyzw (`matrix_to_quaternion(..., w_last=True)` in the converter).
- **Metadata inside `.motion`/`.pt` does NOT survive.** `RobotState.from_dict` drops non-dataclass keys (`third_party/ProtoMotions/protomotions/simulator/base_simulator/simulator_state.py:245–262`); `MotionLib.save_to_file` writes only `_fields` (`motion_lib.py:666–690`). Provenance MUST be a sidecar file, not an embedded key.
- **Packaged `.pt` fields** (`MotionLib._fields`, `motion_lib.py:118–141`): `gts, grs, gvs, gavs, dvs, dps, length_starts, motion_lengths, motion_dt, motion_num_frames, motion_weights, contacts, motion_files, lrs, goal_states`. Per-clip layout: `length_starts[i] : length_starts[i]+motion_num_frames[i]`.
- **Global body trajectory (`gts`/`grs`) is left unchanged** by the correction (invariant #1). The validated runtime fix never touched `gts`/`grs`, so matching it exactly means leaving them alone; whether mimic body-tracking reward needs `gts`/`grs` corrected is an open question (Task 3, explicitly tested & documented, not silently resolved).
- **Robot factory:** `robot_config("soma23")` → `Soma23RobotConfig()` (`third_party/ProtoMotions/protomotions/robot_configs/factory.py:44–47`). Two cwd-dependent asset lookups need the repair currently in `knockout/eval/harness.py:84–125`.
- **Experiment interface:** `train_agent.py` requires `--robot-name --simulator --num-envs --batch-size --motion-file --experiment-path --experiment-name` (`third_party/ProtoMotions/protomotions/train_agent.py:150–196`). The experiment module exposes `env_config`, `agent_config`, `configure_robot_and_simulator`, `motion_lib_config`, etc. (`third_party/ProtoMotions/examples/experiments/mimic/mlp.py`). `configure_robot_and_simulator` sets `contact_bodies=["all_left_foot_bodies","all_right_foot_bodies"]` (`mlp.py:188–195`) — required for `contact_match_rew`.
- **Epoch math:** `max_epochs = training_max_steps // total_envs // num_steps` (`third_party/ProtoMotions/protomotions/agents/base_agent/agent.py:121–123`). `total_envs = num_envs * world_size`.
- **PPO eval keys:** `eval/gt_error/mean`, `eval/gr_error/mean`, `eval/max_joint_error/mean` (`mlp.py:171–176`), `critic/explained_variance` (`third_party/ProtoMotions/protomotions/agents/ppo/agent.py`).
- **Result model:** `CheckResult(name, passed, backend, evidence, threshold)` and `SuiteResult(suite_name, checks[])` with `.passed`, `.to_dict()`, `write_run(...)` → `runs/eval/<suite>_<ts>/result.json` (`knockout/eval/result.py:12–62`).
- **Test conventions:** synthetic `.pt` builders in `tests/eval/conftest.py` (plain functions, not fixtures); no pytest markers (`pyproject.toml:15–17`); Genesis tests use `GenesisEvalSession`. Run env: `source .venv_wsl/bin/activate` (sets `LD_LIBRARY_PATH=/usr/lib/wsl/lib`), then `python -m pytest tests/eval`. `PYOPENGL_PLATFORM`/`MUJOCO_GL` are auto-set on importing `knockout.eval.harness`.
- **Fixtures on disk:** shipped mini `third_party/ProtoMotions/data/motion_for_trackers/soma23_bones_seed_mini.pt` (61 clips); single clip `third_party/ProtoMotions/data/soma-kimodo-generated/proto/output.motion`.

**Environment for every command below:**

```bash
cd /home/annguyen/src/knockout-lab-v2
source .venv_wsl/bin/activate
```

**Commit discipline:** one commit per completed task (TDD: test → impl → green → commit). Do not commit until the task's tests pass.

---

## File structure

**New package `knockout/motion/`** (shared by training + eval — this is the single home the review requires):

- `knockout/motion/__init__.py` — package marker.
- `knockout/motion/left_x_correction.py` — the 8 left-side DOF/body name constants (imported, not restated) + `correct_left_x_on_disk(...)` (rewrites `lrs`/`dps`/`dvs` of a packaged `.pt`) + `left_x_dof_indices(...)`/`left_x_body_indices(...)` helpers.
- `knockout/motion/provenance.py` — `CorrectionProvenance` dataclass, `sha256_of_file(...)`, `provenance_path_for(...)`, `write_provenance(...)`, `read_provenance(...)`.
- `knockout/motion/factory.py` — `load_training_motion_lib(...)` shared factory/preflight (identify digest → select correction owner → verify provenance → verify admission PASS → return `MotionLib`); `CorrectionMode` enum; `MotionAdmissionError` exception.
- `knockout/motion/stand_membership.py` — `StandMembership` dataclass + `stand_membership(...)` predicate (idle/stance semantics) independent of physical admission.

**Robot config home:**

- `configs/robot/soma23.py` — `soma23_robot_config(**updates)` (migrated from harness, incl. cwd/asset-root repair) + `mjcf_path_from_robot_config(...)`.
- `knockout/eval/harness.py` — modified to import from `configs/robot/soma23.py` (no restated logic); runtime adapter call made conditional on correction mode.

**Experiment + gate profiles:**

- `knockout/eval/gate_profiles.py` — `GateProfile` dataclass + `STAND_READINESS_V1` frozen profile (all Stage-1 + short-probe thresholds) + `get_profile(name)`.
- `configs/experiment/mimic_stand.py` — plain-Mimic composition; `SHORT_PROBE_EPOCHS = 150`; `training_max_steps_for_epochs(...)`; `GATE_PROFILE = "stand_readiness_v1"`; re-exports `env_config`/`agent_config`/`configure_robot_and_simulator`/`motion_lib_config` from the vendored recipe verbatim.

**Stage-1 probes + short-probe diagnostics:**

- `knockout/eval/checks/stage1_probes.py` — pure-function probe checks (return `CheckResult`).
- `knockout/eval/suites/stage1_probes.py` — `run_stage1_probes(...)` on Genesis.
- `knockout/protomotions_ext/ppo_diagnostics.py` — verify/expose det-vs-stoch, termination dist, reward balance, `action_std`, max per-dim KL.

**Tools (CLIs):**

- `tools/motion/correct_and_admit.py` — batch: convert-adjacent → correct on disk → write provenance → admit → record both predicates → emit stand set.
- `tools/eval/check_stage1.py` — Stage-1 probe CLI.
- `tools/train/launch_stand_short_probe.py` — thin launcher; asserts 150 epochs from resolved config; copies override + digest into run artifacts.

**Tests:** one `tests/**` file per new module, mirroring existing `tests/eval/` layout. New synthetic builder in `tests/eval/conftest.py` for a clip with a **known left-`_x` sign defect** (so correction has something to fix).

---

## Task 1: On-disk left-`_x` correction (provably equivalent to the runtime patch)

**Files:**
- Create: `knockout/motion/__init__.py`
- Create: `knockout/motion/left_x_correction.py`
- Modify: `tests/eval/conftest.py` (add a defective-clip builder)
- Test: `tests/motion/__init__.py`, `tests/motion/test_left_x_correction.py`

The single source of the 8 DOF names already exists in `knockout/eval/soma23_motion.py:13–22` (`_SOMA23_LEFT_X_DOF_NAMES`). Import it — do not restate it.

- [ ] **Step 1: Promote the DOF-name constant to a public name (single home)**

In `knockout/eval/soma23_motion.py`, rename the module constant to public and keep the runtime function working:

```python
SOMA23_LEFT_X_DOF_NAMES: tuple[str, ...] = (
    "LeftShoulder_x", "LeftArm_x", "LeftForeArm_x", "LeftHand_x",
    "LeftLeg_x", "LeftShin_x", "LeftFoot_x", "LeftToeBase_x",
)
```

Replace internal uses of `_SOMA23_LEFT_X_DOF_NAMES` with `SOMA23_LEFT_X_DOF_NAMES`. The body name for each DOF is the DOF name minus the `_x` suffix (e.g. `LeftLeg_x` → body `LeftLeg`).

- [ ] **Step 2: Add a defective-clip builder to `tests/eval/conftest.py`**

This builds a packaged `.pt` whose `lrs`/`dps`/`dvs` carry a nonzero left-`_x` signal, so a correction is observable. Append:

```python
def make_soma23_left_x_defect_motion_pt(tmp_path, num_frames: int = 6, fps: float = 30.0) -> str:
    """A synthetic soma23 MotionLib .pt with a nonzero left-side _x signal in
    lrs/dps/dvs, so left-_x correction is observable (base builder is a static
    zero-rotation pose where negation is a no-op)."""
    import torch
    from protomotions.components.motion_lib import MotionLib
    from protomotions.utils.rotations import quat_to_exp_map
    from configs.robot.soma23 import soma23_robot_config

    ki = soma23_robot_config().kinematic_info
    num_bodies, num_dofs = ki.num_bodies, ki.num_dofs
    body_names = list(ki.body_names)

    lrs = torch.zeros(num_frames, num_bodies, 4)
    lrs[..., 3] = 1.0  # identity quat, xyzw
    # Put a small rotation about a mixed axis on LeftLeg so the _x exp-map
    # component is nonzero and distinguishable from y/z.
    left_leg = body_names.index("LeftLeg")
    angle = torch.linspace(0.1, 0.4, num_frames)
    half = angle / 2
    s = torch.sin(half)
    lrs[:, left_leg, 0] = s * 0.6   # x
    lrs[:, left_leg, 1] = s * 0.8   # y
    lrs[:, left_leg, 2] = 0.0       # z
    lrs[:, left_leg, 3] = torch.cos(half)  # w

    dps = quat_to_exp_map(lrs[:, 1:, :].reshape(-1, 4), w_last=True).reshape(num_frames, num_dofs)
    dvs = torch.zeros(num_frames, num_dofs)

    m = MotionLib.empty(device="cpu")
    m.gts = torch.zeros(num_frames, num_bodies, 3); m.gts[:, :, 2] = 0.95
    m.grs = torch.zeros(num_frames, num_bodies, 4); m.grs[..., 3] = 1.0
    m.gvs = torch.zeros(num_frames, num_bodies, 3)
    m.gavs = torch.zeros(num_frames, num_bodies, 3)
    m.dps = dps
    m.dvs = dvs
    m.lrs = lrs
    m.contacts = torch.zeros(num_frames, num_bodies, dtype=torch.bool)
    for foot in ("LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"):
        m.contacts[:, body_names.index(foot)] = True
    m.length_starts = torch.tensor([0])
    m.motion_lengths = torch.tensor([(num_frames - 1) / fps])
    m.motion_num_frames = torch.tensor([num_frames])
    m.motion_dt = torch.tensor([1.0 / fps])
    m.motion_weights = torch.tensor([1.0])
    m.motion_files = ("defect_clip",)

    pt_path = tmp_path / "left_x_defect.pt"
    m.save_to_file(pt_path)
    return str(pt_path)
```

- [ ] **Step 3: Write the failing test**

Create `tests/motion/__init__.py` (empty) and `tests/motion/test_left_x_correction.py`:

```python
"""On-disk left-_x correction must exactly reproduce the validated runtime
patch on the get_motion_state path, and be idempotent."""
import torch
from protomotions.components.motion_lib import MotionLib, MotionLibConfig

from configs.robot.soma23 import soma23_robot_config
from knockout.eval.soma23_motion import (
    SOMA23_LEFT_X_DOF_NAMES,
    apply_soma23_left_x_sign_correction,
)
from knockout.motion.left_x_correction import correct_left_x_on_disk
from tests.eval.conftest import make_soma23_left_x_defect_motion_pt


def _state_dof(motion_file, dof_names):
    lib = MotionLib(config=MotionLibConfig(motion_file=motion_file), device="cpu")
    ids = torch.zeros(1, dtype=torch.long)
    times = torch.zeros(1)
    return lib.get_motion_state(ids, times).dof_pos.clone()


def test_on_disk_correction_matches_runtime_patch(tmp_path):
    ki = soma23_robot_config().kinematic_info
    dof_names, body_names = list(ki.dof_names), list(ki.body_names)
    src = make_soma23_left_x_defect_motion_pt(tmp_path)

    # runtime-patched reference on the uncorrected file
    ref_lib = MotionLib(config=MotionLibConfig(motion_file=src), device="cpu")
    apply_soma23_left_x_sign_correction(ref_lib, dof_names)
    ids, times = torch.zeros(1, dtype=torch.long), torch.zeros(1)
    runtime_dof = ref_lib.get_motion_state(ids, times).dof_pos.clone()

    corrected = str(tmp_path / "left_x_defect.corrected.pt")
    correct_left_x_on_disk(src, corrected, dof_names, body_names)

    ondisk_dof = _state_dof(corrected, dof_names)
    assert torch.allclose(ondisk_dof, runtime_dof, atol=1e-6), (ondisk_dof - runtime_dof).abs().max()

    # the correction actually changed the left-_x channels vs the raw file
    raw_dof = _state_dof(src, dof_names)
    idx = [dof_names.index(n) for n in SOMA23_LEFT_X_DOF_NAMES]
    assert not torch.allclose(ondisk_dof[:, idx], raw_dof[:, idx])


def test_double_application_returns_to_raw(tmp_path):
    """The pure transform is deliberately involutive; re-correction protection
    lives at the factory boundary (Task 3), not in this function."""
    ki = soma23_robot_config().kinematic_info
    dof_names, body_names = list(ki.dof_names), list(ki.body_names)
    src = make_soma23_left_x_defect_motion_pt(tmp_path)
    once = str(tmp_path / "c1.pt")
    twice = str(tmp_path / "c2.pt")
    correct_left_x_on_disk(src, once, dof_names, body_names)
    correct_left_x_on_disk(once, twice, dof_names, body_names)
    assert torch.allclose(_state_dof(twice, dof_names), _state_dof(src, dof_names), atol=1e-6)


def test_on_disk_correction_preserves_global_trajectory(tmp_path):
    ki = soma23_robot_config().kinematic_info
    dof_names, body_names = list(ki.dof_names), list(ki.body_names)
    src = make_soma23_left_x_defect_motion_pt(tmp_path)
    corrected = str(tmp_path / "c.pt")
    correct_left_x_on_disk(src, corrected, dof_names, body_names)
    raw = torch.load(src, weights_only=False)
    fixed = torch.load(corrected, weights_only=False)
    assert torch.allclose(raw["gts"], fixed["gts"])
    assert torch.allclose(raw["grs"], fixed["grs"])
```

(Three tests: runtime-equivalence, involutivity, and global-trajectory invariance.)

- [ ] **Step 4: Run tests to verify they fail**

Run: `python -m pytest tests/motion/test_left_x_correction.py -v`
Expected: FAIL — `ModuleNotFoundError: knockout.motion.left_x_correction` (and `configs.robot.soma23`, created in Task 4 — if Task 4 not yet done, this task depends on it; see "Task ordering" note below).

- [ ] **Step 5: Write the implementation**

Create `knockout/motion/left_x_correction.py`:

```python
"""Bake the soma23 left-_x sign correction onto a packaged MotionLib .pt.

Equivalent to the validated runtime patch (knockout/eval/soma23_motion.py):
negating the vector-x component of a body's local quaternion negates only the
_x exp-map channel that get_motion_state decodes, leaving _y/_z and the global
body trajectory (gts/grs) unchanged. See the plan's ground-truth section and
docs/superpowers/specs/2026-07-10-soma23-left-side-dof-sign-bug-findings.md."""
from __future__ import annotations

import torch

from knockout.eval.soma23_motion import SOMA23_LEFT_X_DOF_NAMES


def left_x_dof_indices(dof_names: list[str]) -> list[int]:
    return [dof_names.index(name) for name in SOMA23_LEFT_X_DOF_NAMES]


def left_x_body_indices(body_names: list[str]) -> list[int]:
    return [body_names.index(name[: -len("_x")]) for name in SOMA23_LEFT_X_DOF_NAMES]


def correct_left_x_on_disk(
    src_pt: str, dst_pt: str, dof_names: list[str], body_names: list[str]
) -> None:
    """Read src_pt, negate left-_x on lrs (driving field) + dps/dvs (exact
    frame), write dst_pt. Body/DOF indices are resolved by NAME (clean-code /
    genesis rule: never by hardcoded position/offset). Pure involutive
    transform; re-correction protection lives in the shared factory, not here."""
    data = torch.load(src_pt, weights_only=False)
    assert data.get("lrs") is not None, f"{src_pt} has no lrs; correction has no effect on get_motion_state"

    body_idx = left_x_body_indices(body_names)
    lrs = data["lrs"].clone()
    lrs[:, body_idx, 0] *= -1  # xyzw: negate vector-x -> negates exp_map _x only
    data["lrs"] = lrs

    dof_idx = torch.tensor(left_x_dof_indices(dof_names), dtype=torch.long)
    for key in ("dps", "dvs"):
        if data.get(key) is not None:
            t = data[key].clone()
            t[:, dof_idx] *= -1
            data[key] = t

    torch.save(data, dst_pt)
```

`left_x_body_indices` resolves each left-side body index by name from `body_names` (which lists all bodies, root at index 0) — the same index space as `lrs[:, body_idx, :]`. No positional `(d // 3)` arithmetic. The test additionally asserts `body_names.index("LeftLeg")` is the index actually negated.

- [ ] **Step 6: Run tests to verify they pass**

Run: `python -m pytest tests/motion/test_left_x_correction.py -v`
Expected: PASS (3 tests).

- [ ] **Step 7: Commit**

```bash
git add knockout/motion/__init__.py knockout/motion/left_x_correction.py \
        knockout/eval/soma23_motion.py tests/motion tests/eval/conftest.py
git commit -m "feat(motion): on-disk soma23 left-_x correction equivalent to runtime patch"
```

> **Task ordering note:** Task 1's tests import `configs.robot.soma23`. If executing strictly in order, do **Task 4 (robot config home) first**, or temporarily import `soma23_robot_config` from `knockout.eval.harness` and switch the import in Task 4. Recommended execution order: **4 → 1 → 2 → 3 → 5 → 6 → 7 → 8 → 9 → 10 → 11**.

---

## Task 2: Digest-bound correction provenance sidecar

**Files:**
- Create: `knockout/motion/provenance.py`
- Test: `tests/motion/test_provenance.py`

- [ ] **Step 1: Write the failing test**

```python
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
    # sidecar is real JSON, not embedded in the .pt
    assert json.loads(provenance_path_for(dst).read_text())["corrected_digest"] == prov.corrected_digest


def test_missing_provenance_reads_none(tmp_path):
    src = make_soma23_left_x_defect_motion_pt(tmp_path)
    assert read_provenance(src) is None
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/motion/test_provenance.py -v`
Expected: FAIL — `ModuleNotFoundError: knockout.motion.provenance`.

- [ ] **Step 3: Write the implementation**

```python
"""Content-bound correction provenance as a JSON sidecar next to the .pt.
Embedded MotionLib keys do not survive save/load (RobotState.from_dict drops
non-dataclass keys; save_to_file writes only _fields) -- so provenance MUST be
a sidecar."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

_SIDECAR_SUFFIX = ".provenance.json"


@dataclass(frozen=True)
class CorrectionProvenance:
    source_digest: str
    corrected_digest: str
    correction_algo: str
    gate_version: str
    admission_passed: bool


def sha256_of_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance_path_for(pt_path: str) -> Path:
    return Path(str(pt_path) + _SIDECAR_SUFFIX)


def write_provenance(pt_path: str, provenance: CorrectionProvenance) -> Path:
    out = provenance_path_for(pt_path)
    out.write_text(json.dumps(asdict(provenance), indent=2, sort_keys=True))
    return out


def read_provenance(pt_path: str) -> CorrectionProvenance | None:
    path = provenance_path_for(pt_path)
    if not path.exists():
        return None
    return CorrectionProvenance(**json.loads(path.read_text()))
```

- [ ] **Step 4: Run to verify it passes**

Run: `python -m pytest tests/motion/test_provenance.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add knockout/motion/provenance.py tests/motion/test_provenance.py
git commit -m "feat(motion): digest-bound correction provenance sidecar"
```

---

## Task 3: Shared MotionLib factory / preflight (fail-closed, one correction owner)

**Files:**
- Create: `knockout/motion/factory.py`
- Test: `tests/motion/test_factory.py`

This is the enforcement point the review requires: every training/eval load goes through it; it selects exactly one correction owner and rejects the four failure modes.

- [ ] **Step 1: Write the failing test**

```python
"""The shared factory enforces correction ownership + admission before any env
construction. Four rejections: (1) uncorrected + no legacy opt-in, (2)
corrected artifact routed to legacy runtime path, (3) provenance digest
mismatch, (4) admission not PASS."""
import pytest
import torch
from protomotions.components.motion_lib import MotionLib
from configs.robot.soma23 import soma23_robot_config
from knockout.motion.left_x_correction import (
    correct_left_x_on_disk, left_x_dof_indices,
)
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
    assert not getattr(lib, "_soma23_left_x_corrected", False)  # adapter NOT installed


def test_legacy_uncorrected_uses_runtime_adapter(tmp_path):
    src = make_soma23_left_x_defect_motion_pt(tmp_path)
    dof_names = list(soma23_robot_config().kinematic_info.dof_names)
    lib, mode = load_training_motion_lib(
        src, dof_names, device="cpu", gate_version=GATE, allow_legacy_runtime=True,
    )
    assert mode is CorrectionMode.RUNTIME_ADAPTER
    assert getattr(lib, "_soma23_left_x_corrected", False)  # adapter installed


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
    # tamper with the file after provenance was written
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
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/motion/test_factory.py -v`
Expected: FAIL — `ModuleNotFoundError: knockout.motion.factory`.

- [ ] **Step 3: Write the implementation**

```python
"""Shared MotionLib factory/preflight used by BOTH training and eval. Enforces
exactly one correction owner and refuses to build an env on unverified data.
An eval-only admission CLI is not enforcement -- this is."""
from __future__ import annotations

from enum import Enum

from protomotions.components.motion_lib import MotionLib, MotionLibConfig

from knockout.eval.soma23_motion import apply_soma23_left_x_sign_correction
from knockout.motion.provenance import read_provenance, sha256_of_file


class CorrectionMode(Enum):
    ON_DISK = "on_disk"
    RUNTIME_ADAPTER = "runtime_adapter"


class MotionAdmissionError(RuntimeError):
    """Raised when a MotionLib fails correction/admission preflight."""


def load_training_motion_lib(
    motion_file: str,
    dof_names: list[str],
    device: str,
    gate_version: str,
    allow_legacy_runtime: bool = False,
) -> tuple[MotionLib, CorrectionMode]:
    provenance = read_provenance(motion_file)

    if provenance is not None:
        if allow_legacy_runtime:
            raise MotionAdmissionError(
                f"{motion_file} is already corrected on disk (provenance present); "
                "do not route it through the legacy runtime adapter (double-correction)."
            )
        actual = sha256_of_file(motion_file)
        if actual != provenance.corrected_digest:
            raise MotionAdmissionError(
                f"corrected digest mismatch for {motion_file}: file={actual} "
                f"provenance={provenance.corrected_digest}"
            )
        if provenance.gate_version != gate_version:
            raise MotionAdmissionError(
                f"gate version mismatch: provenance={provenance.gate_version} "
                f"required={gate_version}"
            )
        if not provenance.admission_passed:
            raise MotionAdmissionError(
                f"{motion_file} did not pass admission ({gate_version}); refusing to train."
            )
        lib = MotionLib(config=MotionLibConfig(motion_file=motion_file), device=device)
        return lib, CorrectionMode.ON_DISK

    if not allow_legacy_runtime:
        raise MotionAdmissionError(
            f"{motion_file} has no correction provenance and legacy runtime "
            "correction is not enabled. Correct on disk (knockout.motion."
            "left_x_correction) and attach provenance, or pass allow_legacy_runtime=True "
            "for a known-uncorrected legacy eval artifact."
        )
    lib = MotionLib(config=MotionLibConfig(motion_file=motion_file), device=device)
    apply_soma23_left_x_sign_correction(lib, dof_names)
    return lib, CorrectionMode.RUNTIME_ADAPTER
```

- [ ] **Step 4: Run to verify it passes**

Run: `python -m pytest tests/motion/test_factory.py -v`
Expected: PASS (7 tests).

- [ ] **Step 5: Document the open gts/grs question**

Append to `docs/superpowers/specs/2026-07-10-soma23-left-side-dof-sign-bug-findings.md` a short "On-disk correction (Phase 1)" note recording: the on-disk correction leaves `gts`/`grs` unchanged to exactly match the validated runtime patch; whether the mimic **body-tracking** reward (`ref_state.rigid_body_*`) needs `gts`/`grs` corrected is unverified and is gated by the short-probe visual result (Task 11). This is a documentation step (no code); it satisfies the review's requirement to not silently resolve the invariant-#1 question.

- [ ] **Step 6: Commit**

```bash
git add knockout/motion/factory.py tests/motion/test_factory.py \
        docs/superpowers/specs/2026-07-10-soma23-left-side-dof-sign-bug-findings.md
git commit -m "feat(motion): shared fail-closed MotionLib factory with single correction owner"
```

---

## Task 4: Robot-config home at `configs/robot/soma23.py`

**Files:**
- Create: `configs/robot/__init__.py`, `configs/robot/soma23.py`
- Create: `configs/__init__.py`
- Modify: `knockout/eval/harness.py` (import from the new home; delete the local copy)
- Test: `tests/motion/test_robot_config_home.py`

- [ ] **Step 1: Write the failing test**

```python
"""configs/robot/soma23.py is the single soma23 RobotConfig home: absolute
asset_root (cwd-independent), MJCF-derived kinematic_info, importable by
training and eval alike."""
import os
from configs.robot.soma23 import soma23_robot_config, mjcf_path_from_robot_config


def test_robot_config_asset_root_is_absolute_and_exists():
    cfg = soma23_robot_config()
    assert os.path.isabs(cfg.asset.asset_root)
    assert os.path.exists(mjcf_path_from_robot_config(cfg))


def test_robot_config_has_soma23_kinematics():
    cfg = soma23_robot_config()
    assert cfg.kinematic_info.num_bodies == 23
    assert cfg.kinematic_info.num_dofs == 66


def test_harness_reexports_same_factory():
    from knockout.eval import harness
    assert harness.soma23_robot_config is soma23_robot_config
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/motion/test_robot_config_home.py -v`
Expected: FAIL — `ModuleNotFoundError: configs.robot.soma23`.

- [ ] **Step 3: Create the config package + module**

Create empty `configs/__init__.py` and `configs/robot/__init__.py`. Create `configs/robot/soma23.py` by moving the three functions verbatim from `knockout/eval/harness.py:84–132` (`_protomotions_package_root_cwd`, `soma23_robot_config`, `mjcf_path_from_robot_config`). Keep docstrings. Imports needed at top:

```python
"""The single soma23 RobotConfig home (training + eval). MJCF remains the sole
rig truth; this only repairs ProtoMotions' cwd-dependent asset resolution and
does not restate joint counts, limits, or control_info."""
from __future__ import annotations

import contextlib
import os
from pathlib import Path

from protomotions.robot_configs.base import RobotConfig
from protomotions.robot_configs.factory import robot_config as _build_robot_config
```

(Body of the three functions is identical to the current harness versions.)

- [ ] **Step 4: Update the harness to import from the new home**

In `knockout/eval/harness.py`: delete `_protomotions_package_root_cwd`, `soma23_robot_config`, `mjcf_path_from_robot_config` and the now-unused `_build_robot_config` import; add:

```python
from configs.robot.soma23 import soma23_robot_config, mjcf_path_from_robot_config
```

Leave `_patch_genesis_contact_buf_return_type`, `GenesisEvalSession`, etc. unchanged (except the correction-owner change in Task 5).

- [ ] **Step 5: Run tests**

Run: `python -m pytest tests/motion/test_robot_config_home.py tests/eval/test_harness.py -v`
Expected: PASS. (Genesis test `test_harness.py` requires GPU; if unavailable in the execution environment, run at least the two non-Genesis tests and note the Genesis one must pass on the WSL2 box.)

- [ ] **Step 6: Full eval regression**

Run: `python -m pytest tests/eval -q`
Expected: all pre-existing eval tests still pass (import move is behavior-preserving).

- [ ] **Step 7: Commit**

```bash
git add configs/__init__.py configs/robot tests/motion/test_robot_config_home.py knockout/eval/harness.py
git commit -m "refactor(robot): single soma23 RobotConfig home in configs/robot; harness imports it"
```

---

## Task 5: Route the eval harness through the shared factory (correction owner exclusivity)

**Files:**
- Modify: `knockout/eval/harness.py` (`GenesisEvalSession.setup`)
- Test: `tests/eval/test_harness_correction_owner.py`

Currently `setup()` unconditionally calls `apply_soma23_left_x_sign_correction` (`harness.py:228–230`). Replace with the shared factory so corrected-on-disk artifacts do NOT get the runtime adapter.

- [ ] **Step 1: Write the failing test**

```python
"""GenesisEvalSession must not double-correct a corrected-on-disk artifact, and
must fail closed on uncorrected data unless legacy mode is explicitly enabled."""
import pytest
from configs.robot.soma23 import soma23_robot_config
from knockout.motion.left_x_correction import correct_left_x_on_disk
from knockout.motion.provenance import (
    CorrectionProvenance, sha256_of_file, write_provenance,
)
from knockout.motion.factory import MotionAdmissionError
from knockout.eval.harness import GenesisEvalSession
from tests.eval.conftest import make_soma23_left_x_defect_motion_pt

GATE = "clip_admission_v1"


def test_uncorrected_without_legacy_flag_fails_closed(tmp_path):
    src = make_soma23_left_x_defect_motion_pt(tmp_path)
    session = GenesisEvalSession(motion_file=src, gate_version=GATE)  # legacy off by default
    with pytest.raises(MotionAdmissionError):
        session.setup()
```

(A full corrected-vs-legacy behavioral test requires Genesis; add it as a Genesis integration test that asserts `session.correction_mode` equals `ON_DISK` for a corrected artifact and `RUNTIME_ADAPTER` for a legacy one with `allow_legacy_runtime=True`. Keep the fail-closed unit test above runnable without a full sim by having `setup()` run preflight before any Genesis build — see Step 3.)

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/eval/test_harness_correction_owner.py -v`
Expected: FAIL — `GenesisEvalSession` has no `gate_version`/`correction_mode` and does not preflight.

- [ ] **Step 3: Implement**

In `GenesisEvalSession.__init__`, add params `gate_version: str | None = None` and `allow_legacy_runtime: bool = False`; store them and `self.correction_mode = None`.

Run preflight **before** the Genesis scene build so fail-closed does not require a GPU. At the top of `setup()`, before `_patch_genesis_contact_buf_return_type()`, when `self.motion_file is not None`:

```python
from knockout.motion.factory import load_training_motion_lib
# preflight (fail-closed) before building the sim
robot_cfg_names = soma23_robot_config().kinematic_info.dof_names
self._preflighted_lib, self.correction_mode = load_training_motion_lib(
    self.motion_file, list(robot_cfg_names), device=self.device,
    gate_version=self.gate_version, allow_legacy_runtime=self.allow_legacy_runtime,
)
```

Then in the build path, replace the unconditional `apply_soma23_left_x_sign_correction(...)` call (`harness.py:228–230`) with: **do nothing** — the factory already installed the adapter iff the mode is `RUNTIME_ADAPTER`. Because `build_all_components` constructs its own `MotionLib` from `motion_lib_config`, keep using that instance but apply the adapter only when `self.correction_mode is CorrectionMode.RUNTIME_ADAPTER`:

```python
from knockout.motion.factory import CorrectionMode
if self.motion_file is not None and self.correction_mode is CorrectionMode.RUNTIME_ADAPTER:
    apply_soma23_left_x_sign_correction(
        components["motion_lib"], robot_cfg.kinematic_info.dof_names
    )
```

(The preflight `self._preflighted_lib` validates provenance/admission/digest; the env uses the `build_all_components` instance. Both read the same file; the adapter is idempotent per-instance.)

For `gate_version=None` (existing callers that predate this change), default to the constant `knockout.eval.gate_profiles`-owned gate id created in Task 6; until then, callers in tests pass it explicitly.

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/eval/test_harness_correction_owner.py tests/eval/test_harness.py -v`
Expected: fail-closed unit test PASSES; Genesis tests pass on the WSL2 box.

- [ ] **Step 5: Commit**

```bash
git add knockout/eval/harness.py tests/eval/test_harness_correction_owner.py
git commit -m "feat(eval): route harness through shared factory; corrected artifacts skip runtime adapter"
```

---

## Task 6: Versioned gate profile (thresholds out of the experiment)

**Files:**
- Create: `knockout/eval/gate_profiles.py`
- Test: `tests/eval/test_gate_profiles.py`

- [ ] **Step 1: Write the failing test**

```python
"""Gate thresholds live in a versioned, frozen profile the experiment SELECTS
but cannot mutate (prevents self-certification)."""
import dataclasses
import pytest
from knockout.eval.gate_profiles import GateProfile, get_profile, STAND_READINESS_V1


def test_profile_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        STAND_READINESS_V1.zero_action_lean_max_rad = 99.0


def test_get_profile_by_name():
    assert get_profile("stand_readiness_v1") is STAND_READINESS_V1


def test_unknown_profile_raises():
    with pytest.raises(KeyError):
        get_profile("does_not_exist")


def test_profile_declares_required_thresholds():
    p = STAND_READINESS_V1
    for field in ("gate_version", "zero_action_lean_max_rad", "explained_variance_min",
                  "short_probe_epochs", "tracking_offbaseline_gt_error_max"):
        assert hasattr(p, field)
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/eval/test_gate_profiles.py -v`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement**

```python
"""Versioned gate profiles. Thresholds are defined ONCE here; the experiment
module selects a profile by name and never mutates it. Changing a threshold =
new profile id + a recorded reason (a threshold retune to green the ladder is
forbidden -- see CLAUDE.md)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GateProfile:
    gate_version: str
    # Stage-1 probe thresholds
    zero_action_lean_max_rad: float
    joint_clamp_tolerance_rad: float
    torque_saturation_max_fraction: float
    contact_noise_floor_max: float
    # Short-probe (rung 4)
    short_probe_epochs: int
    explained_variance_min: float
    tracking_offbaseline_gt_error_max: float
    action_std_drift_max: float
    kl_max_per_dim: float


STAND_READINESS_V1 = GateProfile(
    gate_version="stand_readiness_v1",
    zero_action_lean_max_rad=0.20,
    joint_clamp_tolerance_rad=1e-3,
    torque_saturation_max_fraction=0.05,
    contact_noise_floor_max=0.10,
    short_probe_epochs=150,
    explained_variance_min=0.30,
    tracking_offbaseline_gt_error_max=0.45,
    action_std_drift_max=0.50,
    kl_max_per_dim=0.05,
)

_PROFILES = {STAND_READINESS_V1.gate_version: STAND_READINESS_V1}


def get_profile(name: str) -> GateProfile:
    return _PROFILES[name]
```

> The numeric values above are the **starting** profile. The exact `explained_variance_min`, `tracking_offbaseline_gt_error_max`, `action_std_drift_max`, and `kl_max_per_dim` must be finalized in Task 10/11 from the plain-Mimic reference (`mlp.py`) log keys before the short probe launches — recorded as a single attributed profile edit, never tuned to green a run.

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/eval/test_gate_profiles.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add knockout/eval/gate_profiles.py tests/eval/test_gate_profiles.py
git commit -m "feat(eval): versioned frozen gate profile (stand_readiness_v1)"
```

---

## Task 7: Stand-membership predicate (independent of physical admission)

**Files:**
- Create: `knockout/motion/stand_membership.py`
- Test: `tests/motion/test_stand_membership.py`

Stand membership is idle/stance semantics computed from clip kinematics, distinct from the physical admission suite. Definition (recorded, testable): a clip is a stand/idle candidate iff, over the whole clip, (a) root horizontal translation stays within a small radius, (b) mean per-frame DOF speed is low, and (c) both feet are planted for a high fraction of frames.

- [ ] **Step 1: Write the failing test**

```python
"""Stand membership is separate from physical admission: a planted, near-static
clip is a member; a locomotion clip (large root travel / high dof speed) is not."""
import torch
from configs.robot.soma23 import soma23_robot_config
from knockout.motion.stand_membership import stand_membership, StandMembership


def _clip(root_xy_travel_m, dof_speed, planted_fraction, num_frames=30):
    ki = soma23_robot_config().kinematic_info
    nb, nd = ki.num_bodies, ki.num_dofs
    body_names = list(ki.body_names)
    gts = torch.zeros(num_frames, nb, 3); gts[:, :, 2] = 0.95
    gts[:, 0, 0] = torch.linspace(0.0, root_xy_travel_m, num_frames)  # root x drift
    dps = torch.zeros(num_frames, nd)
    dps += torch.linspace(0.0, dof_speed, num_frames).unsqueeze(1)
    contacts = torch.zeros(num_frames, nb, dtype=torch.bool)
    planted = int(planted_fraction * num_frames)
    for foot in ("LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"):
        contacts[:planted, body_names.index(foot)] = True
    return gts, dps, contacts, body_names


def test_static_planted_clip_is_stand_member():
    gts, dps, contacts, names = _clip(0.02, 0.01, 1.0)
    m = stand_membership(gts, dps, contacts, names, dt=1 / 30)
    assert isinstance(m, StandMembership) and m.is_member, m


def test_locomotion_clip_is_not_stand_member():
    gts, dps, contacts, names = _clip(1.5, 2.0, 0.4)
    m = stand_membership(gts, dps, contacts, names, dt=1 / 30)
    assert not m.is_member, m
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/motion/test_stand_membership.py -v`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement**

```python
"""Stand/idle membership predicate: root nearly stationary, low DOF speed, feet
planted most of the clip. Independent of the physical clip-admission suite; the
stand set is the intersection of the two (recorded per clip)."""
from __future__ import annotations

from dataclasses import dataclass

import torch

_FOOT_BODIES = ("LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase")
_MAX_ROOT_TRAVEL_M = 0.25
_MAX_MEAN_DOF_SPEED = 0.75  # rad/s, whole-clip mean
_MIN_PLANTED_FRACTION = 0.80


@dataclass(frozen=True)
class StandMembership:
    is_member: bool
    root_travel_m: float
    mean_dof_speed: float
    planted_fraction: float


def stand_membership(
    rigid_body_pos: torch.Tensor,  # [T, num_bodies, 3]
    dof_pos: torch.Tensor,         # [T, num_dofs]
    contacts: torch.Tensor,        # [T, num_bodies] bool
    body_names: list[str],
    dt: float,
) -> StandMembership:
    root_xy = rigid_body_pos[:, 0, :2]
    root_travel = float((root_xy - root_xy[0]).norm(dim=-1).max())

    dof_speed = (dof_pos[1:] - dof_pos[:-1]).abs() / dt
    mean_dof_speed = float(dof_speed.mean()) if dof_pos.shape[0] > 1 else 0.0

    foot_idx = [body_names.index(b) for b in _FOOT_BODIES if b in body_names]
    per_frame_planted = contacts[:, foot_idx].any(dim=-1)
    planted_fraction = float(per_frame_planted.float().mean())

    is_member = (
        root_travel <= _MAX_ROOT_TRAVEL_M
        and mean_dof_speed <= _MAX_MEAN_DOF_SPEED
        and planted_fraction >= _MIN_PLANTED_FRACTION
    )
    return StandMembership(is_member, root_travel, mean_dof_speed, planted_fraction)
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/motion/test_stand_membership.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add knockout/motion/stand_membership.py tests/motion/test_stand_membership.py
git commit -m "feat(motion): stand-membership predicate independent of physical admission"
```

---

## Task 8: Batch correct→admit→stand-set tool

**Files:**
- Create: `tools/motion/__init__.py`, `tools/motion/correct_and_admit.py`
- Test: `tests/motion/test_correct_and_admit_cli.py`

Wraps Tasks 1–3, 7 and the existing `run_clip_admission` into a batch workflow (the current admission CLI is one index at a time). For each clip in a packaged `.pt`: correct on disk (once per file), run admission per motion index, compute stand membership from the corrected replay, write provenance (admission result of the corrected digest), and emit a JSON manifest of `{motion_index: {physical_admission, stand_membership, in_stand_set}}`.

- [ ] **Step 1: Write the failing test (logic-level, admission mocked)**

Admission requires Genesis; test the batch orchestration with `run_clip_admission` and `GenesisEvalSession` monkeypatched to a stub, verifying the manifest structure, provenance write, and intersection logic.

```python
"""Batch tool: corrects on disk once, records physical admission AND stand
membership per clip, and defines the stand set as the intersection."""
import json
from pathlib import Path
import torch
import knockout.motion.correct_and_admit_lib as lib  # thin importable core (see Step 3)
from configs.robot.soma23 import soma23_robot_config
from tests.eval.conftest import make_soma23_left_x_defect_motion_pt


def test_stand_set_is_intersection(tmp_path, monkeypatch):
    src = make_soma23_left_x_defect_motion_pt(tmp_path)

    def fake_admit(motion_file, motion_id, run_root):
        return True  # physical admission PASS

    def fake_membership(motion_file, motion_id):
        return motion_id == 0  # only clip 0 is a stand member

    monkeypatch.setattr(lib, "_physical_admission", fake_admit)
    monkeypatch.setattr(lib, "_stand_membership_for_clip", fake_membership)

    manifest = lib.build_stand_set(
        src, out_dir=tmp_path / "out", gate_version="clip_admission_v1", device="cpu",
    )
    assert manifest["0"]["in_stand_set"] is True
    m = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert m["0"]["physical_admission"] and m["0"]["stand_membership"]
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/motion/test_correct_and_admit_cli.py -v`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement the importable core + thin CLI**

Create `knockout/motion/correct_and_admit_lib.py` with `build_stand_set(...)`, `_physical_admission(...)` (wraps `run_clip_admission`, returns `result.passed`), `_stand_membership_for_clip(...)` (replays via `GenesisEvalSession`, calls `stand_membership`). Correct the whole `.pt` once via `correct_left_x_on_disk`, write provenance with the aggregate admission (per-clip results in the manifest), and write `manifest.json`. Then create `tools/motion/correct_and_admit.py` as an argparse wrapper (`--motion-file`, `--out-dir`, `--gate-version`, `--device`) calling `build_stand_set`.

Keep `build_stand_set` under ~30 lines by extracting `_physical_admission` and `_stand_membership_for_clip`.

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/motion/test_correct_and_admit_cli.py -v`
Expected: PASS.

- [ ] **Step 5: Real-data batch run (Genesis, WSL2 box)**

Run against the shipped mini corpus and record the manifest:

```bash
python tools/motion/correct_and_admit.py \
  --motion-file third_party/ProtoMotions/data/motion_for_trackers/soma23_bones_seed_mini.pt \
  --out-dir runs/stand_set/mini_v1 --gate-version stand_readiness_v1
```

Expected: `runs/stand_set/mini_v1/manifest.json` with per-clip `physical_admission`, `stand_membership`, `in_stand_set`. Confirm motion 0 (`idle`) is `in_stand_set: true` and locomotion clips (2,3,5,6,8) are `stand_membership: false` even where `physical_admission: true` (this is the review's §2.4 evidence, now enforced by code).

- [ ] **Step 6: Commit**

```bash
git add tools/motion knockout/motion/correct_and_admit_lib.py tests/motion/test_correct_and_admit_cli.py
git commit -m "feat(motion): batch correct+admit tool; stand set = admission ∩ stand membership"
```

---

## Task 9: Experiment composition module (`configs/experiment/mimic_stand.py`)

**Files:**
- Create: `configs/experiment/__init__.py`, `configs/experiment/mimic_stand.py`
- Test: `tests/train/__init__.py`, `tests/train/test_mimic_stand_experiment.py`

Composes the plain-Mimic recipe **verbatim** from the vendored `examples/experiments/mimic/mlp.py` (re-export its `env_config`, `agent_config`, `configure_robot_and_simulator`, `motion_lib_config`, `terrain_config`, `scene_lib_config`, `apply_inference_overrides`). Adds `SHORT_PROBE_EPOCHS`, the `training_max_steps` derivation, Genesis sim params, and gate-profile selection. No reward coefficients are restated or changed.

- [ ] **Step 1: Write the failing test**

```python
"""The experiment module derives training_max_steps for exactly
SHORT_PROBE_EPOCHS, selects (not defines) a gate profile, and reuses the plain
Mimic recipe verbatim including configure_robot_and_simulator."""
import importlib
from configs.experiment import mimic_stand as exp
from knockout.eval.gate_profiles import get_profile


def test_short_probe_epochs_matches_profile():
    assert exp.SHORT_PROBE_EPOCHS == get_profile(exp.GATE_PROFILE).short_probe_epochs == 150


def test_training_max_steps_yields_exact_epochs():
    num_envs, num_steps, world_size = 1024, 24, 1
    tms = exp.training_max_steps_for_epochs(exp.SHORT_PROBE_EPOCHS, num_envs, num_steps, world_size)
    assert tms // (num_envs * world_size) // num_steps == exp.SHORT_PROBE_EPOCHS


def test_reexports_plain_mimic_recipe():
    vendored = importlib.import_module("examples.experiments.mimic.mlp")
    assert exp.env_config is vendored.env_config
    assert exp.agent_config is vendored.agent_config
    assert exp.configure_robot_and_simulator is vendored.configure_robot_and_simulator


def test_gate_profile_is_selected_not_redefined():
    # experiment stores a profile NAME (str), not thresholds
    assert isinstance(exp.GATE_PROFILE, str)
```

(If `examples.experiments.mimic.mlp` is not importable as a package, import it by file path with `importlib.util` in both the test and the module; the vendored `examples/` may lack `__init__.py`. Verify importability first: `python -c "import examples.experiments.mimic.mlp"`. If it fails, use a file-path loader helper in `configs/experiment/mimic_stand.py` and assert the loaded module's function identities in the test instead.)

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/train/test_mimic_stand_experiment.py -v`
Expected: FAIL — module missing.

- [ ] **Step 3: Verify vendored recipe importability, then implement**

```bash
python -c "import examples.experiments.mimic.mlp as m; print(m.env_config, m.configure_robot_and_simulator)"
```

If that prints two callables, implement with direct re-export:

```python
"""Plain-Mimic stand experiment: the composition home for training runtime
config. Reward recipe is the vendored examples/experiments/mimic/mlp.py
VERBATIM (no coef/shape changes). Thresholds live in a gate profile this module
only SELECTS. Genesis sim params: fps=60, decimation=2, substeps=2 (soma23
robot_config default -- not restated here)."""
from __future__ import annotations

from examples.experiments.mimic.mlp import (  # verbatim recipe
    env_config, agent_config, configure_robot_and_simulator,
    motion_lib_config, terrain_config, scene_lib_config, apply_inference_overrides,
)

from knockout.eval.gate_profiles import get_profile

GATE_PROFILE = "stand_readiness_v1"
SHORT_PROBE_EPOCHS = get_profile(GATE_PROFILE).short_probe_epochs  # 150


def training_max_steps_for_epochs(epochs: int, num_envs: int, num_steps: int, world_size: int) -> int:
    """Inverse of agent.py's max_epochs = training_max_steps // total_envs //
    num_steps. Returns the smallest training_max_steps giving exactly `epochs`."""
    total_envs = num_envs * world_size
    return epochs * total_envs * num_steps
```

If the vendored `examples` is NOT importable, add a file-path loader:

```python
import importlib.util
from pathlib import Path
import protomotions

def _load_vendored_mlp():
    root = Path(protomotions.__file__).resolve().parent.parent
    path = root / "examples" / "experiments" / "mimic" / "mlp.py"
    spec = importlib.util.spec_from_file_location("_vendored_mimic_mlp", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

_mlp = _load_vendored_mlp()
env_config = _mlp.env_config
agent_config = _mlp.agent_config
configure_robot_and_simulator = _mlp.configure_robot_and_simulator
motion_lib_config = _mlp.motion_lib_config
terrain_config = _mlp.terrain_config
scene_lib_config = _mlp.scene_lib_config
apply_inference_overrides = _mlp.apply_inference_overrides
```

and update the test's `vendored` reference accordingly (`configs.experiment.mimic_stand._mlp`).

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/train/test_mimic_stand_experiment.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add configs/experiment tests/train
git commit -m "feat(experiment): mimic_stand composition home; 150-epoch derivation; gate-profile selection"
```

---

## Task 10: Stage-1 probe suite + PPO diagnostics (Genesis)

**Files:**
- Create: `knockout/eval/checks/stage1_probes.py`, `knockout/eval/suites/stage1_probes.py`
- Create: `knockout/protomotions_ext/ppo_diagnostics.py`
- Create: `tools/eval/check_stage1.py`
- Test: `tests/eval/test_stage1_probes.py`

Probes required by the design rung 3: zero-action lean (≥200 steps), bounded-random NaN/Inf, joint-clamp, torque saturation, contact noise floor, default-pose render, foot geometry, config-wired. Thresholds come from the gate profile — never inline.

- [ ] **Step 1: Write failing pure-function tests (no Genesis)**

Test the probe **checks** as pure functions over synthetic tensors (matching the existing `knockout/eval/checks/` pattern), asserting each returns a `CheckResult` with the right `name`/`passed`/`backend`/`evidence`/`threshold` and gates on the profile value. Example for zero-action lean:

```python
import torch
from knockout.eval.gate_profiles import STAND_READINESS_V1 as P
from knockout.eval.checks.stage1_probes import zero_action_lean_within_bound


def test_zero_action_lean_pass_and_fail():
    steps = 250
    upright = torch.zeros(steps, 3); upright[:, 2] = -1.0  # projected gravity ~ down
    ok = zero_action_lean_within_bound(upright, max_lean_rad=P.zero_action_lean_max_rad)
    assert ok.passed and ok.backend == "genesis" and "max_lean_rad" in ok.threshold

    tilted = torch.zeros(steps, 3); tilted[:, 0] = -1.0  # fully sideways
    bad = zero_action_lean_within_bound(tilted, max_lean_rad=P.zero_action_lean_max_rad)
    assert not bad.passed
```

Write analogous pass/fail tests for `finite_states_under_bounded_random`, `joint_positions_within_clamp`, `torque_below_saturation`, `contact_noise_below_floor`, and `foot_geometry_plausible`.

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/eval/test_stage1_probes.py -v`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement the pure-function checks**

Create `knockout/eval/checks/stage1_probes.py`. Each function takes tensors + a threshold from the profile and returns `CheckResult(name=..., passed=..., backend="genesis", evidence=..., threshold=...)`. "Lean" gates on horizontal projected-gravity magnitude over the window (per design rung 3), not CoM at t=0. Keep each function ≤30 lines.

- [ ] **Step 4: Verify existing PPO diagnostics; implement only the gaps**

First inventory what the vendored PPO already logs:

```bash
python - <<'PY'
import inspect, protomotions.agents.ppo.agent as a
src = inspect.getsource(a)
for key in ("explained_variance", "action_std", "kl", "termination", "reward"):
    print(key, key in src)
PY
```

Create `knockout/protomotions_ext/ppo_diagnostics.py` exposing a single `required_diagnostic_keys()` returning the exact log keys to assert post-run: `eval/gt_error/mean`, `eval/gr_error/mean`, `eval/max_joint_error/mean`, `critic/explained_variance`, plus whichever of `action_std`, per-dim KL, termination-distribution, reward-component keys the inventory shows already logged. For any **missing** required diagnostic, implement a thin, pure logging helper here (no vendored edit) that the launcher (Task 11) can call on the agent's metrics dict. Document which keys were present vs added.

- [ ] **Step 5: Implement the Genesis suite + CLI**

Create `knockout/eval/suites/stage1_probes.py::run_stage1_probes(device, gate_profile, run_root)` that builds a `GenesisEvalSession` (motion_file=None, i.e. obs/probe mode), drives the zero-action window and bounded-random inputs, collects tensors, calls the pure checks with profile thresholds, and `write_run`s the `SuiteResult`. Create `tools/eval/check_stage1.py` (argparse `--device`, `--gate-profile`, default `stand_readiness_v1`) mirroring `tools/eval/check_obs.py`.

- [ ] **Step 6: Run pure-function tests + a Genesis smoke run**

```bash
python -m pytest tests/eval/test_stage1_probes.py -v
python tools/eval/check_stage1.py --gate-profile stand_readiness_v1
```

Expected: unit tests PASS; the Genesis suite prints `[PASS] ...` per probe and `stage1_probes: PASSED` (or a recorded FAIL with evidence) on the WSL2 box. `backend=="genesis"` on the probe checks.

- [ ] **Step 7: Commit**

```bash
git add knockout/eval/checks/stage1_probes.py knockout/eval/suites/stage1_probes.py \
        knockout/protomotions_ext/ppo_diagnostics.py tools/eval/check_stage1.py \
        tests/eval/test_stage1_probes.py
git commit -m "feat(eval): Stage-1 Genesis probe suite + PPO diagnostic key contract"
```

---

## Task 11: Short-probe launcher + gate ladder run (150 epochs, Genesis)

**Files:**
- Create: `tools/train/__init__.py`, `tools/train/launch_stand_short_probe.py`
- Create: `configs/experiment/overrides/short_probe.example.yaml` (immutable named override template)
- Test: `tests/train/test_launch_short_probe.py`

- [ ] **Step 1: Write the failing test (assertion logic, no training)**

```python
"""The launcher asserts the resolved config yields exactly SHORT_PROBE_EPOCHS
and copies the override + its digest into run artifacts before launching."""
import pytest
from configs.experiment import mimic_stand as exp
from tools.train.launch_stand_short_probe import assert_exact_epochs


def test_assert_exact_epochs_pass():
    num_envs, num_steps, world_size = 1024, 24, 1
    tms = exp.training_max_steps_for_epochs(150, num_envs, num_steps, world_size)
    assert_exact_epochs(tms, num_envs, num_steps, world_size, expected=150)


def test_assert_exact_epochs_mismatch_raises():
    with pytest.raises(AssertionError, match="epochs"):
        assert_exact_epochs(999_999, 1024, 24, 1, expected=150)
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/train/test_launch_short_probe.py -v`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement the launcher**

`assert_exact_epochs(training_max_steps, num_envs, num_steps, world_size, expected)` recomputes `max_epochs` with `agent.py`'s formula and asserts equality with an offending-value message. The `main()`:
1. Loads `configs/experiment/mimic_stand.py`, reads `SHORT_PROBE_EPOCHS` and `GATE_PROFILE`.
2. Preflights the motion file via `knockout.motion.factory.load_training_motion_lib(..., gate_version=<profile.gate_version>)` — fail closed before spawning training.
3. Computes `training_max_steps = exp.training_max_steps_for_epochs(...)` from CLI `--num-envs`/`--num-steps`/world size.
4. Copies the chosen override file + its sha256 into `runs/<experiment_name>/` artifacts.
5. Shells out to `python third_party/ProtoMotions/protomotions/train_agent.py` with `--robot-name soma23 --simulator genesis --experiment-path configs/experiment/mimic_stand.py --motion-file <corrected stand .pt> --num-envs ... --batch-size ... --experiment-name ...` and the derived `training_max_steps` override.
6. After first resolve, asserts `resolved_configs.pt` yields exactly `SHORT_PROBE_EPOCHS` (load it, recompute, `assert_exact_epochs`).

Add `configs/experiment/overrides/short_probe.example.yaml` documenting overridable per-run knobs (`num_envs`, `batch_size`, `num_steps`). Overrides are immutable named files copied per run (never edit the experiment module for a run).

- [ ] **Step 4: Run the assertion tests**

Run: `python -m pytest tests/train/test_launch_short_probe.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Execute the gate ladder (WSL2 box, real backend)**

Follow `.cursor/rules/training-execution-protocols.mdc`. In order, hard-stop on any failure:

```bash
# Rung 0 — admission (already produced the stand set in Task 8)
cat runs/stand_set/mini_v1/manifest.json          # confirm in_stand_set clips

# Rung 1 — obs faithfulness
python tools/eval/check_obs.py

# Rung 2 — visual oracle: FULL clip (or deterministic coverage set) per stand clip
python tools/eval/admit_clips.py --motion-file <corrected stand .pt> \
  --motion-index 0 --render-dir runs/visual/stand_clip0   # repeat per stand clip

# Rung 3 — Stage-1 probes
python tools/eval/check_stage1.py --gate-profile stand_readiness_v1

# Rung 4 — short probe, exactly 150 epochs
python tools/train/launch_stand_short_probe.py \
  --stand-motion <corrected stand .pt> --num-envs 1024 --num-steps 24 --batch-size 16384 \
  --experiment-name stand_short_probe_v1
```

Rung 4 success (all must hold): completes 150 epochs without NaN/Inf; `eval/gt_error/mean` moves off the topple baseline within the profile band; `critic/explained_variance` ≥ profile min; deterministic eval tracked separately from stochastic (no det-collapse while stoch healthy); termination distribution, reward-component balance, `action_std` drift, and max per-dim KL all recorded and within profile bounds. Hard-stop on crash/NaN, flat baseline, EV collapse, det/stoch divergence, or config mismatch.

- [ ] **Step 6: Finalize the gate profile band (single attributed edit, if needed)**

If the reference plain-Mimic log-key ranges require adjusting `tracking_offbaseline_gt_error_max` / `explained_variance_min` / `action_std_drift_max` / `kl_max_per_dim`, make **one** attributed edit creating `stand_readiness_v1` values from the reference recipe (`mlp.py`) — never tuned to green this specific run. Record the reasoning in the commit message and the results doc.

- [ ] **Step 7: Record the run + supersede clause**

Add a `docs/run-ledger.md` row (Run | Change | Key result | Verdict) **only** for the real 150-epoch probe, plus a Decisions block. Add to the guardrail-hardening plan (`docs/superpowers/plans/2026-07-11-clip-admission-guardrail-hardening.md`) an explicit note that this Phase-1 work supersedes its temporary retention of the runtime correction: corrected artifacts must use the on-disk path; the runtime adapter is bounded to known-uncorrected legacy digests via `allow_legacy_runtime=True`.

- [ ] **Step 8: Commit**

```bash
git add tools/train configs/experiment/overrides tests/train/test_launch_short_probe.py \
        docs/run-ledger.md docs/superpowers/plans/2026-07-11-clip-admission-guardrail-hardening.md
git commit -m "feat(train): 150-epoch short-probe launcher with fail-closed preflight + epoch assert"
```

---

## Final verification

- [ ] Full test suite green:

```bash
python -m pytest tests/eval tests/motion tests/train -q
```

- [ ] Grep for leaked literals (single-home invariant): no `action_scale`, `fps`, `decimation`, `substeps`, or epoch/threshold literals restated in `tools/` or `knockout/` outside `configs/experiment/mimic_stand.py`, `configs/robot/soma23.py`, and `knockout/eval/gate_profiles.py`.

```bash
rg -n "decimation|substeps|action_scale|SHORT_PROBE|short_probe_epochs" tools knockout configs | rg -v "configs/experiment|configs/robot|gate_profiles|mimic_stand"
```

Expected: no hits that define values (imports/reads only).

- [ ] No vendored edits:

```bash
git status --porcelain third_party/ProtoMotions
```

Expected: empty.

---

## Design → task coverage map

| Design exit signal (§8) | Task |
|---|---|
| 1. Shared factory enforces provenance + admission before env construction | 3, 5, 11 |
| 2. Correction owners mutually exclusive; double-apply rejected | 1, 3, 5 |
| 3. Stand set = admission ∩ stand membership; both recorded per clip | 7, 8 |
| 4. `configs/robot/soma23.py` single robot home | 4 |
| 5. Experiment owns composable config; thresholds in profiles; `resolved_configs.pt` matches | 6, 9, 11 |
| 6. Obs-faithfulness + visual gate pass for stand set | 11 (rungs 1–2) |
| 7. Stage-1 probes built + green; 150-epoch probe launchable with pre-launch assert | 9, 10, 11 |
| 8. Rung-4 diagnostics (det/stoch, termination, reward balance, action_std, KL) or hard-stop | 10, 11 |
| 9. Full-clip / deterministic-coverage visual rendering with recorded verdict | 11 (rung 2) |
| Additional: batch admission workflow | 8 |
| Additional: supersede guardrail-hardening runtime-retention | 3, 11 |
| Additional: on-disk correction invariants (gts/grs unchanged, applied once) | 1, 3 |
