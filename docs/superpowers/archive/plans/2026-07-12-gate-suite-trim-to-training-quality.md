# Gate-Suite Trim to Training-Quality Implementation Plan

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Delete the rig/pose/physics premise-check gates and keep only the gates that
guarantee training quality + signal integrity, per the audit decision
(`docs/superpowers/specs/2026-07-12-stage1-gate-suite-audit.md`).

**Architecture:** The gate model collapses to two buckets — **pre-training** (config-wired,
obs-faithfulness, clip **data**-correctness) and **post-training** (training-quality metrics +
visual). This plan does only the **deletions + governing-doc edits**; building the
post-training training-quality *evaluator* is a separate plan after the first run.

**Tech Stack:** Python, pytest, Genesis/ProtoMotions eval harness. No new dependencies.

**Scope note — what is NOT deleted:** obs-faithfulness suite, config-wired assertion, and the
clip-admission **data** checks (`finite_motion_data`, `bone_length_invariant`,
`load_fidelity_to_reference`, `reference_contacts_present`, `left_right_sides_not_swapped`).

**Open decision (non-blocking, deferred):** the removed profile fields are rig thresholds, not
training-quality thresholds, and no *kept* threshold value changes — so `gate_version` stays
`stand_readiness_v1` for now. Whether to bump the version / rename it functionally is revisited
in the post-training-gate plan (it would force clip re-admission, which happens then anyway).

---

### Task 1: Delete the Stage-1 zero-action rig suite

**Files:**
- Delete: `knockout/eval/suites/stage1_probes.py`
- Delete: `knockout/eval/checks/stage1_probes.py`
- Delete: `tools/eval/check_stage1.py`
- Delete: `tests/eval/test_stage1_probes.py`

- [ ] **Step 1: Confirm no other module imports the Stage-1 suite**

Run: `rg -n "stage1_probes|check_stage1|zero_action_lean|foot_geometry_plausible|torque_below_saturation|contact_noise_below_floor|joint_positions_within_clamp|finite_states_under_bounded_random" --glob '!docs/**' --glob '!*.md'`
Expected: matches only inside the four files being deleted (and nowhere else).

- [ ] **Step 2: Delete the four files**

Delete all four paths listed above.

- [ ] **Step 3: Verify no dangling references remain**

Run: `rg -n "stage1_probes|check_stage1" --glob '!docs/**' --glob '!*.md'`
Expected: no matches.

- [ ] **Step 4: Run the eval test suite**

Run: `python -m pytest tests/eval -q`
Expected: PASS (fewer tests; no import errors).

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "refactor: remove Stage-1 zero-action rig probe suite (audit: rig/physics premise-checks redundant to tracking gate)"
```

---

### Task 2: Trim the gate profile to training-quality + kept fields

**Files:**
- Modify: `knockout/eval/gate_profiles.py`
- Test: `tests/eval/test_gate_profiles.py`

- [ ] **Step 1: Replace the `GateProfile` dataclass and `STAND_READINESS_V1` instance**

Remove the four rig-probe fields (`zero_action_lean_max_rad`, `joint_clamp_tolerance_rad`,
`torque_saturation_max_fraction`, `contact_noise_floor_max`). Resulting file body:

```python
@dataclass(frozen=True)
class GateProfile:
    gate_version: str
    short_probe_epochs: int
    explained_variance_min: float
    tracking_offbaseline_gt_error_max: float
    action_std_drift_max: float
    kl_max_per_dim: float


STAND_READINESS_V1 = GateProfile(
    gate_version="stand_readiness_v1",
    short_probe_epochs=150,
    explained_variance_min=0.30,
    tracking_offbaseline_gt_error_max=0.45,
    action_std_drift_max=0.50,
    kl_max_per_dim=0.05,
)
```

Keep the module docstring and `_PROFILES` / `get_profile` unchanged.

- [ ] **Step 2: Update `test_gate_profiles.py` to stop referencing removed fields**

Replace the frozen-check and required-thresholds test to use a kept field:

```python
def test_profile_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        STAND_READINESS_V1.explained_variance_min = 99.0


def test_profile_declares_required_thresholds():
    p = STAND_READINESS_V1
    for field in ("gate_version", "short_probe_epochs", "explained_variance_min",
                  "tracking_offbaseline_gt_error_max", "action_std_drift_max",
                  "kl_max_per_dim"):
        assert hasattr(p, field)
```

- [ ] **Step 3: Run the gate-profile tests**

Run: `python -m pytest tests/eval/test_gate_profiles.py -q`
Expected: PASS.

- [ ] **Step 4: Verify no code references removed fields**

Run: `rg -n "zero_action_lean_max_rad|joint_clamp_tolerance_rad|torque_saturation_max_fraction|contact_noise_floor_max" --glob '!docs/**' --glob '!*.md'`
Expected: no matches.

- [ ] **Step 5: Commit**

```bash
git add knockout/eval/gate_profiles.py tests/eval/test_gate_profiles.py
git commit -m "refactor: drop rig-probe thresholds from gate profile, keep training-quality set"
```

---

### Task 3: Trim clip-admission to data-correctness only

**Files:**
- Modify: `knockout/eval/suites/clip_admission.py`
- Test: `tests/eval/test_clip_admission_suite.py`

Keep: `finite_motion_data`, `bone_length_invariant`, `load_fidelity_to_reference`,
`reference_contacts_present`, `left_right_sides_not_swapped`.
Drop: `self_penetration_within_bound`, `foot_slide_within_bound`,
`root_xy_within_foot_stance_hull`, `foot_up_axis_near_vertical`,
`joint_angles_within_generic_ceiling`.

- [ ] **Step 1: Remove the physics-check imports**

Delete these imports from the top of `clip_admission.py`:

```python
from knockout.eval.anatomical_limits import GENERIC_HINGE_CEILING_RAD
from knockout.eval.body_geometry import body_bounding_radii, self_collision_exclusion_pairs
```

From the `clip_kinematics` import group, keep only:

```python
from knockout.eval.checks.clip_kinematics import (
    bone_length_invariant,
    finite_motion_data,
    load_fidelity_to_reference,
    reference_contacts_present,
)
```

Delete the entire `from knockout.eval.checks.clip_poses import (...)` block.
Keep `from knockout.eval.checks.clip_topology import left_right_sides_not_swapped`.

- [ ] **Step 2: Replace the body of `run_clip_admission` after `decoded_dof_pos` is built**

From `result.add(finite_motion_data(...))` through the end of the `try` block, use:

```python
        result.add(
            finite_motion_data(
                session.motion_lib.gts[start:end],
                session.motion_lib.grs[start:end],
                session.motion_lib.dps[start:end],
                local_rigid_body_rot=lrs_slice,
                decoded_dof_pos=decoded_dof_pos,
            )
        )
        if not result.passed:
            return result, replay

        kinematic_info = session.kinematic_info
        result.add(
            bone_length_invariant(session.motion_lib.gts[start:end], kinematic_info.parent_indices)
        )

        replay = session.replay_motion(motion_id=motion_id)

        result.add(
            load_fidelity_to_reference(
                replay.dof_pos, replay.reference_dof_pos, kinematic_info.hinge_axes_map
            )
        )

        result.add(reference_contacts_present(replay.reference_contacts))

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

Delete the now-unused `FOOT_BODY_NAMES` / `FOOT_GROUPS` module constants and the
`mjcf_path`, `body_radii`, `mjcf_exclude_pairs`, `foot_body_indices`, `foot_groups`,
and `robust_contacts` locals. Keep the `write_run(..., extra={... "dynamic_trackability":
"unverified"})` tail unchanged.

- [ ] **Step 3: Remove the self-penetration test; keep the rest**

In `tests/eval/test_clip_admission_suite.py`, delete
`test_standing_pose_clip_admission_includes_self_penetration_check` entirely, and simplify the
stale assertion in `test_clip_admission_fails_closed_without_contacts` (line ~24) to:

```python
    assert result.passed is False
```

- [ ] **Step 4: Run the clip-admission suite tests**

Run: `python -m pytest tests/eval/test_clip_admission_suite.py -q`
Expected: PASS. The stretched-limb and no-contacts fail-closed tests still fail loud for the
right reason (`bone_length_invariant`, `reference_contacts_present`).

- [ ] **Step 5: Verify the dropped checks are gone**

Run: `rg -n "self_penetration_within_bound|foot_slide_within_bound|root_xy_within_foot_stance_hull|foot_up_axis_near_vertical|joint_angles_within_generic_ceiling" knockout/eval/suites/clip_admission.py`
Expected: no matches. (The check *functions* remain in their modules — unused, not deleted, in case a later stance gate wants them.)

- [ ] **Step 6: Commit**

```bash
git add knockout/eval/suites/clip_admission.py tests/eval/test_clip_admission_suite.py
git commit -m "refactor: clip-admission keeps data-correctness checks, drops physics/rig checks"
```

---

### Task 4: Update the governing rules (protocol rule + CLAUDE.md)

**Files:**
- Modify: `.cursor/rules/training-execution-protocols.mdc` (§1)
- Modify: `.claude/rules/training-execution-protocols.md` (mirror — keep byte-identical to the `.mdc` body)
- Modify: `CLAUDE.md` (lines ~13, ~27, ~44)

- [ ] **Step 1: Rewrite protocol §1 to the two-bucket model**

Replace the 11-row probe table + 4-stage ladder in §1 with the pre-training / post-training
model. Pre-training gates (run before spending training compute): **config-wired**,
**obs-faithfulness** (once per rig), **clip-admission data-correctness** (once per clip-set).
Post-training gates (require run metrics): **training-quality** (tracking-error vs baseline,
`explained_variance ≥ min`, `kl_max_per_dim ≤ cap`, `action_std` drift ≤ cap) + **visual gate**.
Explicitly state the retired rig/pose/physics premise-checks and the rationale: *the
tracking-quality metric is the universal backstop — bad rig/pose/physics manifests as bad
tracking, so a separate physics premise-check is redundant.* Keep the "gates run on the real
backend, assert it, eliminate-not-predict" discipline and the ledger-entry section unchanged.

- [ ] **Step 2: Mirror the same body into `.claude/rules/training-execution-protocols.md`**

Copy the edited §1 verbatim so the two rule copies stay in sync (CLAUDE.md loads the `.claude`
copy).

- [ ] **Step 3: Update the three CLAUDE.md references**

- Line ~13: change "Stage 3 pre-run gate ladder" phrasing to "the post-training training-quality
  gate on an actual PPO/imitation run."
- Line ~27: replace the "(replay → zero-action → short probe → full)" ladder with
  "(pre-training faithfulness gates → train → post-training training-quality + visual gate)".
- Line ~44: keep the `.claude/rules/training-execution-protocols.md` reference (its content now
  describes the two-bucket model).

- [ ] **Step 4: Verify no stale rig-gate mandate remains in the governing docs**

Run: `rg -n "zero-action|Stage-1 probe" CLAUDE.md .cursor/rules/training-execution-protocols.mdc .claude/rules/training-execution-protocols.md`
Expected: matches only in a clearly-labeled "retired" note, if any — not as a mandated gate.

- [ ] **Step 5: Commit**

```bash
git add CLAUDE.md .cursor/rules/training-execution-protocols.mdc .claude/rules/training-execution-protocols.md
git commit -m "docs: gate ladder becomes pre-training faithfulness + post-training quality (retire rig/physics premise-checks)"
```

---

### Task 5: Update the eval-gates catalog

**Files:**
- Modify: `docs/eval-gates-catalog.md`

- [ ] **Step 1: Mark retired gates and trim the clip-admission entry**

In the "Stage-1 probe suite" section, add a `RETIRED 2026-07-12` note with the audit-doc
reference and the reason (rig/physics premise-checks redundant to the post-training tracking
gate). In "Named gates from run history", mark the stance/pose gates (reachability,
stabilizability, sole-flatness, pose-sanity) `RETIRED` for the same reason — but keep their
**pitfall** text (it is still institutional knowledge if a stance gate is ever rebuilt). In the
clip-admission description, trim the pass-signal list to the kept data checks.

- [ ] **Step 2: Verify**

Run: `rg -n "RETIRED 2026-07-12" docs/eval-gates-catalog.md`
Expected: the retired-gate notes are present.

- [ ] **Step 3: Commit**

```bash
git add docs/eval-gates-catalog.md
git commit -m "docs: mark rig/physics premise-check gates retired in the eval-gates catalog"
```

---

## Self-Review

- **Spec coverage:** deletions (Task 1–3), CLAUDE.md/protocol edits (Task 4), catalog (Task 5).
  The pipeline design doc (`2026-07-09-...`) is updated outside this plan (design-of-record).
  Post-training training-quality *evaluator* is explicitly out of scope (separate plan).
- **Placeholder scan:** none — every edit shows exact paths and resulting content.
- **Consistency:** kept-check names match across Task 3 body, imports, and tests; kept profile
  fields match across Task 2 dataclass and the test.
- **Risk:** dropping clip-admission physics checks means a physically-implausible clip can now be
  admitted; the post-training tracking gate + visual gate are the intended backstop (recorded in
  the audit doc). `finite`/`bone-length`/`load-fidelity`/`handedness`/`contacts` still catch data
  corruption (the left-`_x` bug class).
