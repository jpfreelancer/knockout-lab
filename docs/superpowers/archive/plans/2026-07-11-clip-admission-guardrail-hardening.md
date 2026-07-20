# Clip-Admission Guardrail Hardening Implementation Plan

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close every silent identity/coverage defect found in the 2026-07-11 clip-admission guardrail audit so a green (or red) gate verdict always measures the requested clip, frame-by-frame, on the tensors the pipeline actually consumes.

**Architecture:** Keep all fixes in knockout-owned code (`knockout/eval/`, `tools/eval/`) — zero edits under `third_party/ProtoMotions/`. Critical path: replace `env.step()`-driven kinematic replay with an exact-frame reset loop (eliminates double `motion_times` advance and mid-clip wraps). Then fail-closed on missing contacts, require motion pinning on multi-motion libraries, align finiteness/ceiling checks with the consumed `lrs→get_motion_state` path, share the left-`_x` sign correction with every soma23 MotionLib consumer, and re-scan motions 0–9 to refresh the results doc (not the run ledger).

**Tech Stack:** ProtoMotions `d85bc21` (pristine) · Genesis `1.0.0` · existing `knockout/eval` gate suite · `pytest tests/eval` · MuJoCo visual oracle for renders only.

**Source audit:** conversation findings (double-advance timing probe; contacts silent-skip; sign-fix scope; `motion_id=None` footgun; `finite_motion_data`/`joint_ceil` tensor choice; mid-replay assert gap; `root_xy` circle approximation).

**Commits:** do **not** create git commits unless the user explicitly asks. Mark task checkboxes done via evidence (tests + re-scan), not commits.

**Out of scope:** converter rewrite of left-`_x` (monkeypatch remains until a dedicated converter plan); true convex-hull rewrite of `root_xy` beyond a documented approximation note + regression guard; training-env wiring beyond extracting a reusable sign-correction helper training can import later.

---

## Methodological guardrails

- **Gates run on Genesis.** Timing and `load_fidelity` verification use the real backend. Assert `backend=="genesis"` where applicable.
- **Single variable per task.** Do not retune foot-slide / tilt thresholds in this plan; re-scan after Task 1 may change pass rates — record them, do not “fix” by relaxing bounds.
- **Green ≠ success.** Re-scan updates the results spec; nothing goes in `docs/run-ledger.md` (training runs only).
- **No vendored edits.** Monkeypatches / harness loops only.
- **Sign fix stays.** `_apply_soma23_left_x_sign_correction` remains required for soma23 + BONES-SEED `lrs` clips.

**Superseded by Phase 1 foundation (2026-07-11):** `knockout/motion/` now owns on-disk left-`_x` correction with digest-bound provenance and a shared `load_training_motion_lib` factory. Corrected artifacts must use the on-disk path (`CorrectionMode.ON_DISK`); the runtime adapter is bounded to known-uncorrected legacy digests via `allow_legacy_runtime=True` only. See `docs/superpowers/plans/2026-07-11-phase1-foundation-and-stand-readiness.md`.

---

## File map

| File | Responsibility |
|---|---|
| `knockout/eval/harness.py` | Exact-frame replay; motion-id require/assert; shared sign-correction entry; optional `post_physics` isolation if still needed |
| `knockout/eval/suites/clip_admission.py` | Fail-closed missing contacts; pass `reference_dof_pos` into ceiling check; require pin when multi-motion |
| `knockout/eval/checks/clip_kinematics.py` | `finite_motion_data` covers consumed path (`lrs` / decoded dof) |
| `knockout/eval/checks/clip_poses.py` | `joint_angles_within_generic_ceiling` documents/uses commanded reference; `root_xy` docstring honesty |
| `knockout/eval/soma23_motion.py` (create) | Single home for left-`_x` sign correction (import, never redefine) |
| `tools/eval/visualize_motion_genesis.py` | Apply same sign correction after MotionLib load |
| `tools/eval/admit_clips.py` / `render_motion.py` | Already pin; add multi-motion validation messaging if needed |
| `tests/eval/test_harness.py` | Monotonic times, no wraps, pin required, mid-replay id stable |
| `tests/eval/test_clip_admission_suite.py` | Missing-contacts FAIL |
| `tests/eval/test_clip_kinematics.py` / `test_clip_poses.py` | Finiteness on `lrs`; ceiling on reference |
| `docs/superpowers/specs/2026-07-10-clip-admission-gate-results.md` | Phase 6: hardening + re-scan table |
| `docs/eval-gates-catalog.md` | Pass-signal updates only if check semantics change |

---

## Known facts (verified before writing this plan)

- Double advance: `BaseEnv.post_physics_step` → `MimicMotionManager.post_physics_step()` (`motion_times += env_dt`) then `KinematicReplayControl.step()` (`motion_times += sync_motion_dt`). Measured: one `env.step` advances `2*dt`; motion 0 (440 frames) wraps twice; motion 7 (182 frames) wraps twice.
- MotionLib `motion_lengths` uses `(num_frames - 1) / fps` on the shipped mini and on `make_soma23_standing_motion_pt`. Even **1×** `env.step` replay for `num_frames` steps can trip `get_done_tracks` near the end — so “only skip `post_physics_step`” is **insufficient**. Exact-frame drive is required.
- `KinematicReplayControl` is the only control that also advances `motion_times`; normal Mimic training is unaffected by this eval bug.
- Mini corpus `contacts` are present and non-all-zero; MotionLib still sets `contacts=None` when all-zero — silent skip is a latent false-green.
- Sign correction exists only in `GenesisEvalSession.setup()`; `visualize_motion_genesis.py` does not apply it.
- Existing test `test_replay_motion_returns_one_frame_per_motion_frame` checks tensor **shapes** only — not time monotonicity or wrap absence.

---

## Task 1: Exact-frame kinematic replay (kills double-advance + wraps)

**Files:**
- Modify: `knockout/eval/harness.py` (`GenesisEvalSession.replay_motion`, add `_apply_kinematic_frame` helper)
- Test: `tests/eval/test_harness.py`

- [ ] **Step 1: Write failing tests for timing identity**

Add to `tests/eval/test_harness.py`:

```python
def test_replay_motion_times_are_monotonic_and_cover_each_frame(tmp_path):
    motion_file = make_soma23_standing_motion_pt(tmp_path, num_frames=8)
    session = GenesisEvalSession(motion_file=motion_file, motion_id=0)
    session.setup()
    try:
        replay = session.replay_motion(motion_id=0)
    finally:
        session.close()

    times = replay.motion_times.detach().cpu()
    assert times.shape[0] == 8
    deltas = times[1:] - times[:-1]
    assert (deltas > 0).all(), f"non-monotonic or wrap in motion_times: {times.tolist()}"
    # Exact-frame drive: times equal frame_index * dt (within float tolerance)
    dt = float(times[1] - times[0])
    for i, t in enumerate(times.tolist()):
        assert abs(t - i * dt) < 1e-4, f"frame {i}: time {t} != {i * dt}"


def test_replay_motion_keeps_pinned_motion_id(tmp_path):
    from tests.eval.conftest import make_soma23_two_motion_pt

    motion_file = make_soma23_two_motion_pt(tmp_path, num_frames=6)
    session = GenesisEvalSession(motion_file=motion_file, motion_id=1)
    session.setup()
    try:
        assert int(session.env.motion_manager.motion_ids[0].item()) == 1
        replay = session.replay_motion(motion_id=1)
        assert int(session.env.motion_manager.motion_ids[0].item()) == 1
    finally:
        session.close()
    assert replay.dof_pos.shape[0] == 6
```

- [ ] **Step 2: Run tests — confirm they fail on current `env.step` replay**

```bash
cd /home/annguyen/src/knockout-lab-v2 && source .venv_wsl/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
python -m pytest tests/eval/test_harness.py::test_replay_motion_times_are_monotonic_and_cover_each_frame \
  tests/eval/test_harness.py::test_replay_motion_keeps_pinned_motion_id -v
```

Expected: `test_replay_motion_times_are_monotonic_and_cover_each_frame` FAIL (wrap / non-monotonic / wrong spacing under 2× advance).

- [ ] **Step 3: Implement exact-frame replay in the harness**

Replace the body of `GenesisEvalSession.replay_motion` so it **does not call `self.env.step()`**. For each `frame_id in range(num_frames)`:

1. Assert pinned `motion_ids[0] == motion_id` (and re-assert every frame).
2. `ref_state = self.motion_lib.get_motion_state_exact_frame(ids, frame_tensor)`.
3. Zero velocities (same as `KinematicReplayControl`).
4. Build `ResetState.from_robot_state(ref_state)`, apply the same terrain/spawn offset helper the control uses (`get_spawn_to_ref_pose_offset_with_terrain_height_correction`), `simulator.reset_envs(...)`.
5. Read back body/dof state; append `motion_times = frame_id * motion_dt` (from `motion_lib.motion_dt[motion_id]`).
6. Append `reference_dof_pos` / contacts from the same `ref_state` (sign correction already on `get_motion_state*`).

Extract a private method `_set_kinematic_frame(self, motion_id: int, frame_id: int) -> RobotState` so the loop stays ≤30 lines.

Do **not** edit `kinematic_replay_control.py`. Optionally leave a one-line comment in `replay_motion` docstring citing the double-advance interaction and why exact-frame bypasses it.

- [ ] **Step 4: Re-run Task 1 tests + existing harness tests**

```bash
python -m pytest tests/eval/test_harness.py -v
```

Expected: all PASS, including the old shape test.

- [ ] **Step 5: Live timing smoke on shipped motion 0 (optional but recommended)**

```bash
# same env exports as above
python - <<'PY'
import torch
from knockout.eval.harness import GenesisEvalSession
pt = "third_party/ProtoMotions/data/motion_for_trackers/soma23_bones_seed_mini.pt"
s = GenesisEvalSession(motion_file=pt, device="cuda", motion_id=0)
s.setup()
try:
    r = s.replay_motion(0)
    t = r.motion_times.cpu()
    wraps = int((t[1:] < t[:-1] - 1e-4).sum())
    print("frames", t.numel(), "wraps", wraps, "first", float(t[0]), "last", float(t[-1]))
    assert wraps == 0
finally:
    s.close()
PY
```

Expected: `wraps 0`, `first ≈ 0`, `frames == motion_num_frames[0]`.

---

## Task 2: Require motion pin on multi-motion libraries

**Files:**
- Modify: `knockout/eval/harness.py` (`setup` / `__init__` validation)
- Test: `tests/eval/test_harness.py`

- [ ] **Step 1: Write failing test**

```python
def test_multi_motion_library_requires_motion_id(tmp_path):
    from tests.eval.conftest import make_soma23_two_motion_pt
    import pytest

    motion_file = make_soma23_two_motion_pt(tmp_path)
    session = GenesisEvalSession(motion_file=motion_file, motion_id=None)
    with pytest.raises(ValueError, match="motion_id"):
        session.setup()
```

- [ ] **Step 2: Run — expect FAIL (currently setup succeeds)**

```bash
python -m pytest tests/eval/test_harness.py::test_multi_motion_library_requires_motion_id -v
```

- [ ] **Step 3: Implement validation in `setup()` after MotionLib exists**

After `build_all_components` / env construction, if `self.motion_file is not None` and `self.motion_lib.num_motions() > 1` and `self.motion_id is None`, raise:

```python
raise ValueError(
    f"motion_file has {self.motion_lib.num_motions()} motions; pass motion_id=... "
    "to GenesisEvalSession to pin which clip Genesis replays. Leaving it None "
    "silently samples a random motion (clip-admission false measurement)."
)
```

Keep `motion_id=None` legal for `motion_file=None` (obs-faithfulness) and for single-motion files.

- [ ] **Step 4: Run harness tests**

```bash
python -m pytest tests/eval/test_harness.py -v
```

Expected: PASS.

---

## Task 3: Fail closed when reference contacts are missing

**Files:**
- Modify: `knockout/eval/suites/clip_admission.py` (replace silent `if contacts is not None` block)
- Optionally add: `knockout/eval/checks/clip_kinematics.py` helper `reference_contacts_present`
- Test: `tests/eval/test_clip_admission_suite.py` (or new focused test)

- [ ] **Step 1: Write failing test**

Build a synthetic `.pt` like `make_soma23_standing_motion_pt` but with `contacts` all False / absent so MotionLib yields `reference_contacts is None` after replay. Assert suite includes a failed check named `reference_contacts_present` (or equivalent) and does **not** claim overall PASS.

```python
def test_clip_admission_fails_closed_without_contacts(tmp_path):
    # fixture: standing motion with contacts = None / all-zero discarded
    ...
    result, _ = run_clip_admission(motion_file=..., source_topology=SourceTopology.SOMA_SUBSELECT, motion_id=0)
    names = {c.name: c.passed for c in result.checks}
    assert "reference_contacts_present" in names
    assert names["reference_contacts_present"] is False
    assert result.passed is False
    # Must not silently omit foot checks without a recorded failure
    assert "foot_slide_within_bound" not in names or names.get("reference_contacts_present") is False
```

- [ ] **Step 2: Run — expect FAIL against current silent skip**

- [ ] **Step 3: Implement fail-closed branch**

In `run_clip_admission`, replace the bare `if replay.reference_contacts is not None:` with:

```python
if replay.reference_contacts is None:
    result.add(CheckResult(
        name="reference_contacts_present",
        passed=False,
        backend="none",
        evidence={"reason": "MotionLib contacts missing or discarded (all-zero)"},
        threshold={},
    ))
else:
    robust_contacts = robust_planted_mask(...)
    result.add(foot_slide_within_bound(...))
    result.add(root_xy_within_foot_stance_hull(...))
    result.add(foot_up_axis_near_vertical(...))
```

- [ ] **Step 4: Run suite + kinematics tests**

```bash
python -m pytest tests/eval/test_clip_admission_suite.py tests/eval/test_clip_kinematics.py -v
```

Expected: PASS.

---

## Task 4: Extract shared soma23 sign correction; wire visualizer

**Files:**
- Create: `knockout/eval/soma23_motion.py` (move `_SOMA23_LEFT_X_DOF_NAMES` + `_apply_soma23_left_x_sign_correction` here; public name `apply_soma23_left_x_sign_correction`)
- Modify: `knockout/eval/harness.py` (import from `soma23_motion`, delete local copy)
- Modify: `tools/eval/visualize_motion_genesis.py` (apply after MotionLib is built — hook the earliest post-load point in the monkeypatched `mlv.main` path)
- Test: existing tests must still pass; add a unit test that calling apply twice is idempotent

- [ ] **Step 1: Move helper to `knockout/eval/soma23_motion.py` and re-export from harness if needed for back-compat**

- [ ] **Step 2: In `visualize_motion_genesis.py`, after ProtoMotions builds its MotionLib (patch `MotionLib` load or wrap `mlv.main` setup), call `apply_soma23_left_x_sign_correction(motion_lib, dof_names)`**

Concrete approach (prefer the smallest hook that runs before playback):

```python
from knockout.eval.soma23_motion import apply_soma23_left_x_sign_correction

_real_motion_lib_init = ...  # or patch build_all_components / MotionLib.load

# After mlv constructs robot + motion_lib, before the play loop:
# apply_soma23_left_x_sign_correction(motion_lib, robot_config.kinematic_info.dof_names)
```

If the visualizer constructs MotionLib inside `mlv.main` without a clean hook, wrap `MotionLib.__init__` / `load_motions_from_file` at instance level immediately after import of `mlv`, mirroring the contact-buf patch style already in that file.

- [ ] **Step 3: Run eval tests**

```bash
python -m pytest tests/eval -v
```

Expected: same pass baseline as pre-change (modulo new tests).

- [ ] **Step 4: Document in module docstring that training env construction must call the same helper (or fix the converter) before mimic reward reads `get_motion_state`**

---

## Task 5: `finite_motion_data` covers the consumed path

**Files:**
- Modify: `knockout/eval/checks/clip_kinematics.py` (`finite_motion_data` signature and/or suite call site)
- Modify: `knockout/eval/suites/clip_admission.py`
- Test: `tests/eval/test_clip_kinematics.py`

- [ ] **Step 1: Write failing test**

A fixture where `dps` is finite but `lrs` contains a NaN (or where decoded `dof_pos` from `get_motion_state_exact_frame` would be non-finite) must FAIL `finite_motion_data`.

- [ ] **Step 2: Extend the check**

Prefer suite-level: after session setup, sample `get_motion_state_exact_frame` for the motion’s frame range (or check `motion_lib.lrs[start:end]` when present) and pass those tensors into `finite_motion_data` in addition to `gts`/`grs`/`dps`.

Keep evidence keys explicit: `lrs_finite` / `decoded_dof_pos_finite` so a failure names the field.

- [ ] **Step 3: pytest the kinematics module + suite**

```bash
python -m pytest tests/eval/test_clip_kinematics.py tests/eval/test_clip_admission_suite.py -v
```

---

## Task 6: Ceiling check uses commanded reference DOFs

**Files:**
- Modify: `knockout/eval/suites/clip_admission.py` (pass `replay.reference_dof_pos`)
- Modify: `knockout/eval/checks/clip_poses.py` (docstring: commanded clip, not Genesis readback)
- Test: `tests/eval/test_clip_poses.py`

- [ ] **Step 1: Write failing test**

Synthetic `dof_pos` (clamped/safe) vs `reference_dof_pos` (exceeds ceiling) — check must FAIL when given the reference tensor.

- [ ] **Step 2: Change suite call to**

```python
result.add(
    joint_angles_within_generic_ceiling(
        replay.reference_dof_pos, kinematic_info.dof_names, GENERIC_HINGE_CEILING_RAD
    )
)
```

- [ ] **Step 3: pytest**

```bash
python -m pytest tests/eval/test_clip_poses.py -v
```

---

## Task 7: `root_xy` honesty + regression guard (no threshold retune)

**Files:**
- Modify: `knockout/eval/checks/clip_poses.py` (`root_xy_within_foot_stance_hull` docstring)
- Test: keep existing planted-foot grouping tests; add one comment-level assertion in docstring only unless a cheap geometric unit test already exists

- [ ] **Step 1: Update docstring to state explicitly** that the “hull” is a **circle around the planted-body centroid** with radius = max distance to planted bodies + margin — **not** a convex hull of sole geometry. Point at `docs/eval-gates-catalog.md` reachability pitfall.

- [ ] **Step 2: Add a one-line note to `docs/eval-gates-catalog.md` under clip validity / pose-sanity** that this gate’s support check is centroid-circle, not sole-corner convex hull — so it does not claim static-oracle reachability.

Do **not** change `margin` or implement full convex hull in this plan (separate plan if a false-green is measured later).

---

## Task 8: Full eval suite + motions 0–9 re-scan + results doc

**Files:**
- Modify: `docs/superpowers/specs/2026-07-10-clip-admission-gate-results.md` (add **Phase 6 — Guardrail hardening**)
- Do **not** modify `docs/run-ledger.md`

- [ ] **Step 1: Run full eval tests**

```bash
cd /home/annguyen/src/knockout-lab-v2 && source .venv_wsl/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
python -m pytest tests/eval -v
```

Record pass/fail counts. Known pre-existing Genesis order-flaky failures (if still present) must be called out as unchanged vs `git stash` baseline — not as regressions from this work.

- [ ] **Step 2: Re-scan motions 0–9 with current code**

```bash
PT=third_party/ProtoMotions/data/motion_for_trackers/soma23_bones_seed_mini.pt
mkdir -p runs/eval/guardrail_hardening_rescan
for idx in 0 1 2 3 4 5 6 7 8 9; do
  echo "=== MOTION $idx ==="
  python -m tools.eval.admit_clips --motion-file "$PT" --motion-index $idx \
    --source-topology soma_subselect --device cuda \
    --run-root runs/eval/guardrail_hardening_rescan || true
done
```

Build the 10×9 pass/fail table (same columns as Phase 5).

- [ ] **Step 3: Write Phase 6 in the results spec**

Must include:
- Root cause of double-advance (cite `post_physics_step` + `KinematicReplayControl.step`)
- Why exact-frame replay was chosen over “skip one += dt” (MotionLib `(n-1)/fps` length still wraps under 1× `env.step`)
- Fail-closed contacts, pin requirement, finiteness/ceiling tensor fixes, shared sign helper
- Before/after wrap counts on motion 0
- Full re-scan table + whether `foot_slide` / other rates moved (attribute to coverage change, **not** threshold change)
- Explicit: no run-ledger row

- [ ] **Step 4: Decision statement**

One of:
- **Guardrail trustworthy for admission decisions** — re-scan coherent; remaining FAILs are per-clip content for human review.
- **New systemic pattern after timing fix** — stop; open a follow-up calibration plan (do not retune in this plan).

---

## Task coverage matrix (audit → task)

| Audit finding | Task |
|---|---|
| Double `motion_times` advance / mid-clip wraps | Task 1 |
| `motion_id=None` footgun on multi-motion `.pt` | Task 2 |
| Silent skip of foot checks when contacts `None` | Task 3 |
| Sign correction only on harness path / visualizer gap | Task 4 |
| `finite_motion_data` checks unused `dps` path | Task 5 |
| `joint_ceil` on Genesis readback not commanded ref | Task 6 |
| `root_xy` circle-not-hull honesty | Task 7 |
| Mid-replay pin assert | Task 1 (per-frame assert) |
| Refresh trustworthy numbers + docs | Task 8 |

---

## Self-review

- **Spec coverage:** every audit item maps to a task above; training converter fix and true convex hull explicitly deferred with rationale.
- **Placeholders:** none — commands, test sketches, and file paths are concrete.
- **Consistency:** exact-frame replay is the sole timing strategy; Tasks 2–6 assume Task 1’s `ClipReplay` contract (monotonic times, `reference_*` from the same frame).
- **Ledger:** Task 8 forbids `docs/run-ledger.md` edits.

---

## Execution handoff

**Plan complete and saved to `docs/superpowers/plans/2026-07-11-clip-admission-guardrail-hardening.md`.**

Two execution options:

1. **Subagent-Driven (recommended)** — fresh subagent per task, review between tasks (especially after Task 1 before broadening).
2. **Inline Execution** — run tasks in this session with checkpoints after Task 1 (timing smoke) and Task 8 (re-scan).

Which approach?
