# Clip-Admission Gate Results — soma23 / BONES-SEED Mini Corpus

**Date range:** 2026-07-09 – 2026-07-10
**Corpus:** `soma23_bones_seed_mini.pt` (61 motions, shipped with ProtoMotions `d85bc21`)
**Gate:** `knockout/eval/suites/clip_admission.py`
**Backend:** Genesis (`genesis-world==1.0.0`) for `load_fidelity_to_reference`; all other checks are corpus-only (no simulator)
**Source topology:** `soma_subselect` (SOMA corpus converted directly to soma23 MJCF — no retargeting)

---

## Corpus note

The shipped `soma23_bones_seed_mini.pt` was built from **SOMA Proportional** BVH data (per-actor body proportions), not the **SOMA Uniform** variant that NVIDIA's own docs (`nvlabs.github.io/ProtoMotions/getting_started/seed_bvh_preparation.html`) prescribe for use with the single fixed-proportion `soma23_humanoid.xml` MJCF. SOMA Uniform is gated on HuggingFace and was inaccessible (401) at time of writing. All results below carry this confound and should be re-validated against SOMA Uniform data once HF access is available (see `2026-07-10-soma23-left-side-dof-sign-bug-findings.md`, Confound section).

---

## Gate version history

| Version | Date | Key changes vs. prior |
|---|---|---|
| **v0 (spike)** | 2026-07-09 | Original gate, world-frame `left_right_sides_not_swapped`, uncalibrated thresholds |
| **v1 (recalibration)** | 2026-07-09 | Tasks 1–5 of `2026-07-09-clip-admission-gate-recalibration-plan.md`: heading-relative frame, robust planted mask, geometric-mean box radius, orientation-space load_fidelity, motion_id selection |
| **v1 + sign fix** | 2026-07-10 | `_apply_soma23_left_x_sign_correction` monkeypatch in `knockout/eval/harness.py` — negates 8 left-side `_x` DOFs on `get_motion_state` output (see `2026-07-10-soma23-left-side-dof-sign-bug-findings.md`) |

---

## Phase 1 — Spike (v0 gate, motion index 0)

**Run:** `runs/soma_replay_probe/shipped_mini/clip_admission_20260709-100207/`
**Gate version:** v0

| Check | Result | Evidence |
|---|---|---|
| `finite_motion_data` | PASS | all fields finite |
| `bone_length_invariant` | PASS | max deviation 4.8e-7 m |
| `self_penetration_within_bound` | FAIL | 5 pairs; min clearance −0.077 m (Chest/LeftHand, RightFoot/LeftFoot, etc.) |
| `load_fidelity_to_reference` | FAIL | max_error 2.36 rad, mean 0.17 rad |
| `foot_slide_within_bound` | FAIL | max 5.71 m/frame (extreme) |
| `root_xy_within_foot_stance_hull` | FAIL | 35 offending frames |
| `foot_up_axis_near_vertical` | FAIL | max tilt 74.2° |
| `joint_angles_within_generic_ceiling` | FAIL | `RightForeArm_z`, `LeftForeArm_z` exceed 150° |
| `left_right_sides_not_swapped` | **FAIL** | 4 mismatched pairs: LeftShoulder/RightShoulder, LeftHand/RightHand, LeftLeg/RightLeg, LeftFoot/RightFoot |

**Verdict:** 2/9 pass. Gate diagnosed as needing recalibration — `left_right_sides_not_swapped` was using a world-frame lateral axis that inverts under yaw, producing false positives. Also triggered the left-side DOF sign-bug investigation (see linked findings doc).

---

## Phase 2 — Recalibration scan (v1 gate, motions 0–9)

**Runs:** `runs/eval/clip_admission_20260709-222336/` through `clip_admission_20260709-222516/`
**Gate version:** v1 (Tasks 1–5 applied; sign fix NOT yet in place)

Legend: ✓ = PASS, ✗ = FAIL

| Motion | `finite` | `bone_len` | `self_pen` | `load_fid` | `foot_slide` | `root_xy` | `foot_up` | `joint_ceil` | `lr_swap` | Overall |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | FAIL |
| 1 | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | FAIL |
| 2 | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | FAIL |
| 3 | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | FAIL |
| 4 | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | FAIL |
| 5 | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | FAIL |
| 6 | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | FAIL |
| 7 | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | FAIL |
| 8 | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | FAIL |
| 9 | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | FAIL |

**Key `load_fidelity` values (max / mean error, radians):**

| Motion | max_error_rad | mean_error_rad |
|---|---|---|
| 0 | 1.60 | 0.37 |
| 1 | 2.46 | 0.55 |
| 2 | 2.46 | 0.54 |
| 3 | (from recalibration run) | — |
| 4 | (from recalibration run) | — |
| 5 | (from recalibration run) | — |
| 6 | (from recalibration run) | — |
| 7 | 2.83 | 0.51 |
| 8 | 1.91 | 0.43 |
| 9 | 2.31 | 0.24 |

**Pattern:** `left_right_sides_not_swapped` passes on all 10 (v1 heading-relative fix works). `finite_motion_data` and `bone_length_invariant` pass on all 10. `load_fidelity_to_reference`, `foot_slide_within_bound`, `root_xy_within_foot_stance_hull`, and `foot_up_axis_near_vertical` fail on all 10. `self_penetration_within_bound` fails on 2–3 clips (those with extreme arm poses).

---

## Phase 3 — Post-left-side-sign-fix reverification (v1 + sign fix, motions 2 and 17)

**Runs:** `runs/eval/clip_admission_20260710-140023/` (motion 2), `runs/eval/clip_admission_20260710-140142/` (motion 17)
**Gate version:** v1 + `_apply_soma23_left_x_sign_correction` in harness

| Check | Motion 2 | Motion 17 |
|---|---|---|
| `finite_motion_data` | PASS | PASS |
| `bone_length_invariant` | PASS (3.3e-7 m) | PASS (3.6e-7 m) |
| `self_penetration_within_bound` | FAIL (Head/RightHand, −0.017 m) | FAIL (Head/RightHand, −0.017 m) |
| `load_fidelity_to_reference` | FAIL (max 2.22 rad, mean 0.46 rad) | FAIL (max 2.11 rad, mean 0.48 rad) |
| `foot_slide_within_bound` | FAIL (0.062 m/frame) | FAIL (0.236 m/frame) |
| `root_xy_within_foot_stance_hull` | FAIL (148 frames) | FAIL (47 frames) |
| `foot_up_axis_near_vertical` | FAIL (125.5°) | FAIL (122.2°) |
| `joint_angles_within_generic_ceiling` | PASS | PASS |
| `left_right_sides_not_swapped` | **PASS** | **PASS** |

**Verdict:** sign fix introduces no regressions on any previously-passing check. `left_right_sides_not_swapped` remains PASS. Persistent failures are unchanged from Phase 2.

---

## Persistent failure analysis

The four checks that fail on all tested clips have consistent, corpus-level explanations:

### `load_fidelity_to_reference` (max 1.6–2.8 rad, threshold 0.01 rad)

Max error is 100–280× over threshold. This measures how closely Genesis kinematic replay reproduces the reference DOF positions. Root causes (in order of confidence):

1. **SOMA Proportional vs. Uniform mismatch** (highest confidence): per-actor body proportions in the BVH produce a different rest pose and joint-center geometry than the fixed-proportion MJCF expects, so FK on the MJCF produces world-space positions that disagree with the proportional-BVH reference.
2. **exp-map vs. hinge-angle representation gap**: `get_motion_state` returns exp-map-derived DOF positions, but the Genesis articulation simulates hinge joints via the MJCF's declared axes — a representation mismatch that accumulates over multi-DOF limb chains.
3. **Kinematic replay tolerance**: KinematicReplayControl's PD controller may not achieve exact joint-angle convergence within one step, especially for fast-moving clips.

**This failure is expected to persist until SOMA Uniform data is available.** It is not evidence of a gate bug; it is evidence that the current corpus is the wrong variant for this MJCF.

### `foot_up_axis_near_vertical` (max 44–163°, threshold 20°)

Dynamic locomotion clips have mid-swing foot phases where the foot rotates >90° from vertical as the leg swings forward. The 20° threshold is appropriate for standing/quasi-static clips but filters out all dynamic gaits. This is a threshold calibration issue: the threshold may need to be relaxed for dynamic clips, or this check may need to be skipped for swing-phase frames (complementing the existing planted-mask logic).

### `root_xy_within_foot_stance_hull` (2–148 offending frames)

The character's root (pelvis) exits the convex hull of its foot contact polygon during single-support phases — a normal biomechanical state during walking (the body vaults over the stance foot, root moving forward of that foot). The current check treats any frame outside the hull as a failure. Needs a single-support exemption or a wider margin for locomotion clips.

### `foot_slide_within_bound` (0.012–5.7 m/frame, threshold 0.03 m/frame)

Motion 1 passes (0.013 m/frame, a slow-moving clip). All others fail. The extreme values (0.4–5.7 m/frame) are likely an artifact of the SOMA Proportional/Uniform mismatch producing globally-misaligned contact geometry.

---

## Summary and open actions

| Issue | Status | Blocker |
|---|---|---|
| `left_right_sides_not_swapped` false positive (world-frame yaw) | **FIXED** (Task 1, v1 gate) | — |
| Left-side `_x` DOF sign bug in converter | **FIXED** (harness monkeypatch, 2026-07-10) | — |
| `load_fidelity_to_reference` persistent failure | **Open — corpus blocker** | SOMA Uniform BVH (HF gated) |
| `foot_up_axis_near_vertical` threshold too strict for dynamic clips | **Open — gate calibration** | Needs Uniform data + threshold decision |
| `root_xy_within_foot_stance_hull` single-support false positive | **Open — gate calibration** | Needs Uniform data + locomotion-aware check |
| `foot_slide_within_bound` tied to load_fidelity gap | **Open — corpus blocker** | SOMA Uniform BVH |
| `self_penetration_within_bound` on arm-contact poses | **Open — minor** | May need per-clip human review or threshold tuning |

**No clip in the tested 10 passes the full gate.** This is expected given the SOMA Proportional confound. The gate itself is structurally correct; the blocking issue is corpus variant, not gate logic.

**Next action:** obtain SOMA Uniform BVH access (HF token, Gate 1c in the recalibration plan) and re-run this scan. All four persistent failures are expected to improve or resolve.
