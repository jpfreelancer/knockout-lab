# soma23 Converter: Left-Side X-Axis DOF Sign Bug — Findings

**Date:** 2026-07-10
**Trigger:** Human visual review of the first 10 candidate calibration clips (Task 6, `2026-07-09-clip-admission-gate-recalibration-plan.md`) — user observed the left knee bending backward ("bird leg") in every clip.
**Status:** Bug CONFIRMED real and present in the actual Genesis-simulated/rendered output (fifth session — corrects the fourth session's erroneous "does not reach the pipeline" conclusion). Root cause = converter carries mocap's shared-global-frame left-side rotations into the MJCF's mirrored-left-axis topology with no sagittal reflection. **Fix IMPLEMENTED** (`knockout/eval/harness.py`, 2026-07-10): instance-level monkeypatch on `MotionLib.get_motion_state` and `get_motion_state_exact_frame` that negates the 8 left-side `_x` DOF columns on every returned `dof_pos`/`dof_vel`; idempotent, documented, no vendored-file edit. All 50 eval tests pass. See "Fifth-session correction" and "Fix implementation" below.

## Fifth-session correction: the bug IS in the rendered output (fourth-session conclusion retracted)

The fourth-session "Major revision" concluded the anomaly "does not reach the render pipeline" because negating `dps`/`dvs` didn't change the render. **That inference was wrong and is retracted.** The valid conclusion from that experiment is only: the bug is not in `dps`/`dvs` — it is upstream in `local_rigid_body_rot` (`lrs`), which is exactly the field `get_motion_state()` decodes via `quat_to_exp_map` to produce the `dof_pos` that drives Genesis. Fixing `dps` changes nothing *because `dps` was never the driving field*; that says nothing about whether the driving field is correct.

**Direct confirmation the bug reaches simulated body geometry (not just any intermediate field):** on the `exercise_V001_001__A236` clip, at peak flexion (frame 24) the two hips carry near-identical joint angles (`LeftLeg_x=-12.1°`, `RightLeg_x=-12.9°`) yet the world-space thigh vectors point in **opposite fore-aft directions** (left thigh x=-0.183, right thigh x=+0.167) — read back from `replay.rigid_body_pos`, i.e. the actual Genesis-simulated positions the render draws. Near-equal joint angles producing mirror-opposite world motion is the direct signature of the mirrored MJCF axis (`LeftLeg_x axis="-1 0 0"` vs `RightLeg_x axis="1 0 0"`) being fed a same-signed angle. The user visually confirmed the "bird leg" artifact in this clip's side render.

**Why some clips look fine and others don't (resolves the fourth-session false-negative):** the mechanism is "same-signed joint angle on a mirrored axis → mirror-opposite world bend." On a natural **stride** (jog/walk) the two legs are genuinely asymmetric (one forward, one back), so opposite world directions look plausible — the bug is camouflaged. On a **symmetric** motion (exercise, squat, jumping-jack: both legs meant to move together) the same mechanism visibly breaks one leg. The fourth session checked jog peak-flexion frames (which mask it) and over-generalized to "all clips clean." That was the error; symmetric-motion clips expose the bug plainly.

### Fix identified and validated (fifth session)

**Measurement-axis caveat that misled two earlier sessions:** the affected DOFs are `_x` (rotation *about* the body-local X axis). Negating an `_x` DOF changes the limb's Y/Z (fore-aft/vertical) direction, NOT its X (left-right) projection. Every earlier "negating `_x` changed nothing" observation was reading the thigh's **X** component — the invariant rotation axis — and was meaningless. The flexion signal lives in **Y (fore-aft)**.

**Empirical fix sweep (MuJoCo FK, `exercise_V001_001__A236` frame 24, mirror symmetry = left & right shin share fore-aft sign):**

| Correction on 8 left-side DOFs | L_shin_Y | R_shin_Y | Symmetric? |
|---|---|---|---|
| none (original) | +0.163 | −0.192 | NO (opposite = bird leg) |
| negate `_x` | −0.177 | −0.192 | **YES** |
| negate `_y` | +0.167 | −0.192 | no |
| negate `_z` | +0.163 | −0.192 | no |
| negate `_y,_z` | +0.168 | −0.192 | no |
| negate `_x,_y,_z` | −0.174 | −0.192 | yes (same as `_x` alone) |

Only the `_x` component matters, and negating it restores mirror symmetry. Confirmed end-to-end through the real Genesis replay + render pipeline (not just standalone FK): with `get_motion_state`'s returned `dof_pos`/`dof_vel` negated on the 8 left-side `_x` indices, the `exercise` clip's broken lopsided pose (left arm down / right arm up, asymmetric legs) becomes a clean bilaterally-symmetric star/jumping-jack pose (both arms overhead, legs mirror-symmetric) — visually confirmed by the user's originally-reported artifact disappearing. The arm correction validates scope beyond the legs.

**Correct fix location:** the 8 left-side `_x` DOFs must be negated on the field that is actually consumed — the `dof_pos`/`dof_vel` returned by `MotionLib.get_motion_state()` (and `get_motion_state_exact_frame`), which the vendored code recomputes from `local_rigid_body_rot` via `quat_to_exp_map`. NOT the `dps`/`dvs` raw tensors (the fourth-session fix target), which are a redundant side-path that `get_motion_state` overwrites whenever `lrs` is populated. Implementation follows the harness monkeypatch/wrapper pattern (idempotent, documented, never a vendored-file edit), installed before env construction so it covers eval replay and — once the training env exists — mimic reference generation.

## Fix implementation (2026-07-10, fifth session)

Implemented as `_apply_soma23_left_x_sign_correction(motion_lib, dof_names)` in `knockout/eval/harness.py`, called from `GenesisEvalSession.setup()` immediately after `build_all_components` — before `BaseEnv` is constructed — so every consumer of `motion_lib.get_motion_state` (replay, eval checks, and future mimic reward) sees the corrected values.

**Mechanism:** instance-level method replacement (not class-level patch) on the MotionLib object:
- `motion_lib.get_motion_state` → wrapper that calls original, then negates `dof_pos[:, idx]` and `dof_vel[:, idx]` in-place.
- `motion_lib.get_motion_state_exact_frame` → same pattern.
- Idempotent via `_soma23_left_x_corrected` sentinel on the instance.
- DOF indices resolved once from `dof_names` (from `robot_cfg.kinematic_info.dof_names`) at patch time; stored as a `torch.long` tensor, device-matched at call time.

**Patched at instance level, not class level:** this is a soma23 data-convention quirk specific to the mirrored-MJCF path, not a MotionLib defect. Class-level patching would corrupt any non-soma23 motion lib in the same process.

**Verification:** all 50 eval tests pass (`python -m pytest tests/eval -v`, 2026-07-10). No regressions.

## Summary

The left leg's `_x` DOFs (`LeftLeg_x`, `LeftShin_x`, `LeftFoot_x`, and structurally likely `LeftShoulder_x`/`LeftArm_x`/`LeftForeArm_x`/`LeftHand_x`) in every BONES-SEED-converted clip carry the **wrong sign** relative to what `soma23_humanoid.xml`'s own mirrored-axis convention requires for anatomically correct motion. The rig (MJCF) itself is proven correct and internally self-consistent. The bug is in `data/scripts/convert_soma23_to_proto.py`, which passes the source SOMASkeleton77 body-local rotation matrices straight through (via `rot[:, SOMASKEL77_TO_MJCF_INDICES, :, :]`, a plain index subselection, no per-body reflection) on the unverified assumption that the source rig's left-side local-axis convention already matches soma23's. It doesn't, for the mirrored `_x` hinges.

## Evidence chain

1. **Isolated joint test (naive, same-sign) — visually broken.** Driving `LeftShin_x` and `RightShin_x` to identical +45° in total isolation (zero clip data) renders the right knee bending backward normally and the left knee bending forward ("bird leg"). Reproducible from the bare rig alone. See `/tmp/knee_diag/left_knee_45_side.png` vs `right_knee_45_side.png` (session-local, not committed).

2. **MJCF axis definitions are correctly mirrored by design.** `soma23_humanoid.xml`: `RightShin_x axis='1 0 0'` vs `LeftShin_x axis='-1 0 0'` (same pattern for `Leg_x`, `Foot_x`, and arm equivalents). This mirroring is the *rig's* mechanism for making a physically-mirrored motion decompose consistently.

3. **Direct math proves what "correctly mirrored" requires.** For a hinge rotating about the left-right (X) axis, mirroring a true physical rotation across the sagittal plane (`M = diag(-1,1,1)`) leaves the rotation matrix numerically **unchanged** (`M @ R @ M == R`, confirmed for Leg_x/Shin_x/Foot_x). Decomposing that same (unchanged) matrix onto the MJCF's *mirrored* axis (`-1,0,0` vs `1,0,0`) via `angle_from_matrix_axis` necessarily flips sign: right `+45°` requires left `-45°` for the same anatomical bend — not the same sign.

4. **Confirmed by render: opposite-signed pair is correct.** Feeding the mirrored pair (Right `+45°`, Left `-45°`) renders two normal, symmetric, backward-bending knees. This proves the **rig is internally self-consistent and correct** — it is not the source of the bug.

5. **Real converted clip data violates the required opposite-sign relationship.** Sampled `soma23_bones_seed_mini.pt` motion index 2 (`injured_R_leg_walk_ff_loop_270`): `LeftShin_x` and `RightShin_x` (and `LeftLeg_x`/`RightLeg_x`) take the **same sign simultaneously** throughout normal gait (e.g. frame 138: Left=+66.95°, Right=+42.30°). Per (3)/(4), correct mirroring requires opposite signs. This is the confirmed, reproducible root cause of the visual "reversed left knee."

6. **Traced to the converter's subselection step.** `convert_soma23_to_proto.py:268`: `rot = rot[:, SOMASKEL77_TO_MJCF_INDICES, :, :]` — a plain index lookup from the 77-body source array into MJCF body order, no per-body axis reflection. The source SOMASkeleton77 rig's own local-axis convention for left-side bones is passed through unexamined. `extract_qpos_from_transforms`/`angle_from_matrix_axis` (in vendored `pose_lib.py`) then decomposes onto soma23's mirrored MJCF axes exactly as designed — the decomposition math is not the bug; the mismatch is in what's fed into it.

## Scope

- Confirmed broken: `LeftLeg_x` (hip), `LeftShin_x` (knee) — both directly reproduced and mathematically verified.
- **Confirmed broken on the arm too (2026-07-10, second session):** user visually observed the same reversed-side artifact on the left arm, not just the leg, on a fresh batch of 5 BVH-converted clips (`dancing_routine_V002_002__A238_M`, `exercise_V001_001__A236`, `idle_loop_003__A238`, `jog_ff_stop_270_R_002__A235_M`, `jump_ff_180_R_002__A237` — SOMA Proportional variant, same confound as the walk-clip test below). Quantitative same-sign check on `LeftArm_x`/`RightArm_x` across all 5: 0.92, 1.00, 1.00, 1.00, 1.00 — the same near-100%-same-sign signature as `LeftShin_x`/`RightShin_x` (0.98–1.00 in every clip with meaningful knee motion here). This upgrades the arm from "structurally implicated, not visually confirmable" to directly confirmed, both visually and numerically. `LeftShoulder_x`/`LeftHand_x` same-sign fractions were noisy (0.0–0.98) in this same check — not counted as confirming or refuting anything, since those axes aren't simple locomotion-phase-linked flexion hinges the way `Arm_x`/`Shin_x` are, so "same sign expected" isn't as clean a prior for them.
- Still structurally implicated, not yet directly measured: `LeftFoot_x` (same-sign 0.85–1.00 across the 5 fresh clips above, consistent with but not as clean a signal as Arm/Shin), `LeftForeArm_x` (negligible motion in all 5 fresh clips, inconclusive either way). The converter's y-up→z-up conversion (`create_motion_from_soma23_global_rotations`, `rot1`/`rot2` quaternion conjugation) is applied identically to every body regardless of limb, so the same mismatch is expected uniformly across all of these.
- Every clip with any bilateral gait (i.e., essentially all locomotion content in the corpus) is expected to show this, since it is a converter-level issue, not clip-specific content.
- **Confirmed on a second, independent batch (motion indices 10–19).** User reported the same visual symptom across all of the first batch (indices 0–9); quantitative check on two more clips from the second batch confirms the exact same-sign anomaly:

  | Clip | `LeftShin_x`/`RightShin_x` same-sign frames |
  |---|---|
  | `injured_R_leg_walk_ff_loop_270` (idx 2, first batch) | same-sign throughout sampled frames |
  | `crutches_turn_walk_270_R_fast_001` (idx 15) | 116/116 (100%) |
  | `jog_backward_stop_001` (idx 17) | 219/219 (100%) |

  This is corpus-wide, not isolated to one or two clips.

## Connection to prior findings (re-litigation flag, not yet resolved)

The original spike findings (`2026-07-09-soma-stack-spike-findings.md`, Gate 1a) already flagged `left_right_sides_not_swapped: FAIL` on motion index 0, listing `LeftLeg/RightLeg` and `LeftFoot/RightFoot` among the mismatched pairs — **before** Task 1 of the recalibration plan changed that check to a heading-relative frame (which made it pass). It is now an open question whether the original check was a false positive (fixed by Task 1, as assumed) or was **partially detecting this real sign bug** and the heading-relative fix silenced a true signal along with the false one. Not re-investigated here — flagged for the next admission-gate review pass.

## What this means for Stage B calibration (Task 6/7/8)

No clip in the mini corpus can currently serve as a "known-good" calibration reference for handedness/pose-plausibility checks while this bug is live — even an otherwise-clean walk clip will show a physically-wrong left leg. Task 6 (pick a known-good clip) is blocked on a decision about this bug, not just on finding simpler clip content.

## Second independent line of evidence: MJCF vs. USD convention divergence + a directly-relevant, already-closed upstream issue

Prompted by the user's fair challenge ("why hasn't this been reported if it's a real vendor bug") and a request to check pin freshness. Findings:

- **Pin freshness:** `git fetch origin` shows our pin (`d85bc21`) is only 2 commits / 4 days behind `origin/main`. Neither of the 2 newer commits (`b6f720b`, `49fe5ad`) touches the converter or fixes this issue.
- **One of those 2 commits adds a pretrained-model card for exactly this pairing** (`data/pretrained_models/motion_tracker/soma-bones/MODEL_CARD.md`), confirming `soma23_bones_seed_mini.pt` is NVIDIA's own documented example asset for a real released checkpoint — not an obscure, unused demo file (correcting an earlier overstatement in this doc's provenance section).
- **That model card cites `NVlabs/ProtoMotions#230`** (closed 2026-07-06, 3 days before our pin), which reports the *exact* `motion_tracker/soma-bones` checkpoint + `soma23_bones_seed_mini.pt` motion pairing **tracks correctly on IsaacLab (pelvis mean height 0.81 m, walking-speed locomotion) but falls/ragdolls on MuJoCo and Newton** via `inference_agent.py`. Maintainer's reply: *"all our released models are trained in IsaacLab (PhysX backend) and expected only to work there"* (G1 excepted, since it was trained with domain randomization for cross-sim transfer).
- **Direct inspection of the USD asset (`protomotions/data/assets/usd/soma23_humanoid_flat/soma23_humanoid_flat.usda`)** — the asset IsaacLab/PhysX actually loads for soma23 (there is no pre-authored USD for most other checks, but this one exists and is wired via `Soma23RobotConfig.asset.usd_asset_file_name`) — shows a **real divergence from the MJCF's axis convention**: both `LeftShin_x`/`RightShin_x` and `LeftLeg_x`/`RightLeg_x` declare `localRot0`/`localRot1` ≈ identity quaternion in USD, i.e. the **same, non-mirrored joint-frame orientation for both sides** — unlike the MJCF's explicit `axis="-1 0 0"` (Left) vs `axis="1 0 0"` (Right) mirroring. Confirmed via direct grep of the `.usda` file, not inference.
- **Genesis (this project's actual training backend) loads the MJCF**, not the USD (`asset_file_name`, `protomotions/simulator/genesis/simulator.py:121`) — confirming this project's entire pipeline (Genesis + MuJoCo oracle) sits on the mirrored-axis side of this divergence, the opposite side from IsaacLab/USD.

**What this does and doesn't change about the root-cause conclusion above:**
- Does not overturn it: `convert_soma23_bvh_to_proto.py`'s `extract_qpos_from_transforms` call decomposes onto the MJCF's own `hinge_axes_map` (mirrored axes), so a correct round-trip through that same MJCF convention should self-consistently decode correctly if the *input* global rotations (from the unreflected `SOMASKEL77_TO_MJCF_INDICES` subselection) were anatomically right. The most direct, still-standing locus of the specific numeric anomaly remains that subselection step.
- Materially strengthens the "why hasn't this been reported" answer: NVIDIA's own validated backend for this exact checkpoint+motion pairing is IsaacLab only, confirmed by their own maintainer 3 days before our pin, in response to a *different but related* MuJoCo/Newton parity failure on the same asset pair. A bug that only manifests through the MJCF-consuming path (MuJoCo/Genesis) would not surface in NVIDIA's own IsaacLab-only validation loop.
- Also means this project's backend choice (Genesis + MuJoCo, per `CLAUDE.md`) is now confirmed via a second, independent source to be explicitly outside NVIDIA's supported/tested envelope for this specific motion corpus — not only for this DOF-sign finding, but per #230's own repro, for basic policy-tracking behavior as well.

## Scope confirmed (2026-07-10, third session): all 8 left-side `_x` DOFs, by mechanism + corroborating statistics

Per open decision #2 below, ran a same-sign check (position, restricted to frames where both sides exceed 5°, plus an independent dof_vel same-sign check) across **every** Left/Right `_x` pair, on 4 fresh BVH-converted clips (`dancing_routine`, `exercise`, `jog_ff_stop_270`, `jump_ff_180` — SOMA Proportional, same confound as elsewhere in this doc) via `MotionLib` directly (`/tmp/scope_check.py`, not committed).

**Mechanism-level confirmation (decisive, variant-independent):** direct grep of `soma23_humanoid.xml` shows **every** left-side `_x` joint — `LeftShoulder_x`, `LeftArm_x`, `LeftForeArm_x`, `LeftHand_x`, `LeftLeg_x`, `LeftShin_x`, `LeftFoot_x`, `LeftToeBase_x` — declares `axis='-1.0000 0.0000 0.0000'`, while every Right counterpart declares `axis='1.0000 0.0000 0.0000'`. The mirroring convention is 100% uniform across the whole body, and the converter's buggy subselection step (`convert_soma23_to_proto.py:268`) is applied identically per-body with no per-joint special-casing. There is no code-path reason for the bug to hit some of these 8 joints and not others — the same mismatch-with-source-convention applies uniformly by construction.

**Statistical corroboration, where the clips have clean bilateral test data:**

| DOF pair | pos same-sign (4 clips) | Read |
|---|---|---|
| `Arm_x` | 0.97, 1.00, 1.00, 1.00 | Confirms (already known) |
| `Shin_x` | 1.00, 1.00, 1.00, 1.00 | Confirms (already known) |
| `Foot_x` | 0.89, 1.00, 0.87, 0.94 | Newly confirms quantitatively (was "structurally implicated" only) |
| `Leg_x` | 0.51, 1.00, 0.94, 0.87 | Confirms (already known); one clip (dancing) dips to 0.51 — plausibly independent-limb dance movement breaking the bilateral-symmetry prior, not evidence against the bug (mechanism argument above doesn't depend on this) |
| `Shoulder_x` | 0.00, 1.00, 0.00, n/a | Inconclusive by design — see below |
| `Hand_x` | 0.40, 0.99, 0.68, 0.65 | Inconclusive by design — see below |
| `ForeArm_x` | n/a (negligible motion in all 4 clips) | Inconclusive — no data |
| `ToeBase_x` | n/a, 1.00, n/a, n/a | Inconclusive — motion only in 1/4 clips |

`Shoulder_x`/`Hand_x` inconclusive-by-design, not contradicting: unlike locomotion-phase-linked flexion hinges (knee/hip/ankle bend the same way in-phase during any bilateral gait; elbow swings in-phase during arm-swing), shoulder/wrist rotation legitimately differs left-vs-right during many natural motions (e.g. asymmetric dance gestures, one-handed reaches) — "same sign expected" was never a clean prior for these two, exactly as flagged in the original Scope section above. Their scattered same-sign fractions are consistent with normal asymmetric motion content, not with the bug being absent.

**Conclusion: all 8 left-side `_x` DOFs are in scope for the fix**, on the mechanism argument (decisive) plus statistical confirmation on the 4/8 where the available clips permit a clean test.

## Major revision (2026-07-10, fourth session): the bug does not reach the actual render/replay pipeline

Attempted to implement the user-chosen fix (corrective transform at the env boundary: negate the 8 confirmed-in-scope left-side `_x` DOFs on `MotionLib.dps`/`.dvs` right after construction, in `GenesisEvalSession.setup()`). Verification before/after this change (per `verification-before-completion` discipline) surfaced a finding serious enough to retract the fix and revise the root-cause narrative:

**`MotionLib.get_motion_state()` — the function that actually drives Genesis kinematic replay (`KinematicReplayControl.step()` → `reset_envs`) and, per source inspection, feeds mimic reference state generally — silently discards `dps`/`dvs` and recomputes `dof_pos`/`dof_vel` from a different stored field, `local_rigid_body_rot` (`lrs`, per-body local quaternions), via `quat_to_exp_map`, whenever `lrs` is populated:**

```python
# protomotions/components/motion_lib.py, get_motion_state()
if motion_state_0.local_rigid_body_rot is not None:
    lr = interpolate_quat(motion_state_0.local_rigid_body_rot, motion_state_1.local_rigid_body_rot, blend)
    ...
    motion_state_0.dof_pos = quat_to_exp_map(lr, w_last=True).reshape(b, (j - 1) * 3)
else:
    motion_state_0.dof_pos = interpolate_pos(motion_state_0.dof_pos, motion_state_1.dof_pos, blend)
```

`lrs` is populated for every clip converted via `convert_soma23_bvh_to_proto.py` (confirmed directly: `mlib.lrs.shape == (122, 23, 4)` for the jog clip). So the `else` branch — the one that would actually read the corrected/buggy `dps` — never executes for these clips. The negate-`dps`/`dvs` fix is a **no-op on the real consumption path**, confirmed three ways:
1. Numerically: `get_motion_state()`'s returned `dof_pos` was byte-identical before and after applying the fix to `dps`/`dvs` directly.
2. Visually: rendering the same clip with the fix applied vs. disabled produced **byte-identical frames** (`md5sum` differs only due to non-determinism in unrelated pixels; sampled frames are visually identical).
3. Mechanistically: exp-map decomposition of a quaternion has no dependency on which physical axis (`+X` vs `-X`) an MJCF hinge happens to declare — it's axis-convention-agnostic — so it cannot inherit the mirrored-axis sign artifact that `angle_from_matrix_axis` (used only to compute the static `dps` field at *conversion* time) produces.

**Direct visual re-verification at the frames where the anomaly is clearest:** found the exact frames of peak `LeftShin_x` flexion (65.7°) and peak `RightShin_x` flexion (72.6°) in the jog clip — both are frames where `dps` shows the same-sign anomaly at its most extreme. Rendered both in isolation. **Both show anatomically normal, correctly backward-bending knees.** No "bird leg" artifact at either extreme, for either side. Cross-checked against renders of this and 3 other clips (`dancing_routine`, `exercise`, `idle_loop`) already sitting in `/tmp/bvh_batch_render/` from earlier this session, produced before any code change today — same result, no visible artifact in any of them.

**What this does and doesn't overturn:**
- Does NOT overturn: the static `dps`/`dvs` field genuinely carries a same-sign numerical anomaly relative to what `angle_from_matrix_axis` decomposition onto the MJCF's mirrored axes should produce for symmetric bilateral motion (all the quantitative same-sign measurements in this doc stand as measurements of `dps`, unaffected by this finding). The MJCF-vs-source-rig math (item 3 in the original evidence chain) and the isolated single-joint qpos-injection test (item 1) are also unaffected — those directly exercise the `dps`-consistent, `angle_from_matrix_axis`-style hinge decomposition, a genuinely different code path from `get_motion_state()`.
- DOES overturn: the assumption that this numerical anomaly in `dps` causes the visually-observed "bird leg" artifact through the real training/eval pipeline. `local_rigid_body_rot` (`lrs`) — the field that actually matters for kinematic replay, and very likely for mimic reward/observation computation (reward binds `EnvContext.mimic.ref_state.rigid_body_*`, body-level FK; "reduced coords" obs binds `future_dof_pos`, itself `get_motion_state()`-sourced, i.e. exp-map, not `dps`) — shows no defect in every direct check performed. **Whether `dps`/`dvs` are consumed as literal per-hinge PD targets anywhere in the (not-yet-built) real training path remains open** and is the one path where the MJCF's declared hinge axis actually matters at torque-application time — see open decision 6 below.
- The originally-reported trigger (`docs/superpowers/plans/2026-07-09-clip-admission-gate-recalibration-plan.md` Task 6, first-10-candidate-clips visual review of `soma23_bones_seed_mini.pt`) used a **different, HF-gated, currently-inaccessible corpus** converted by a **different script** (`convert_soma23_to_proto.py`, not `convert_soma23_bvh_to_proto.py`) — never re-verified end-to-end through this pipeline in this investigation. It remains possible that corpus's `.pt` file does not populate `lrs` the same way (untested, blocked on HF access), in which case the `else` branch (using the buggy `dps` directly) could execute for it specifically, and the original visual observation could be real for that corpus while not reproducing on fresh BVH conversions. This is not yet resolved either way.

**Fix reverted.** `knockout/eval/harness.py`'s `_correct_left_side_x_dof_sign_bug` function and its call site have been removed — verified as ineffective for its intended purpose, so leaving it in would misrepresent the codebase's actual behavior.

## Open decisions for the user (status as of 2026-07-10 fifth session)

1. **RESOLVED.** How to fix: implemented as an idempotent instance-level monkeypatch in `knockout/eval/harness.py` — see "Fix implementation" above. Reporting upstream deferred (not required to proceed).
2. **RESOLVED.** Scope confirmed for all 8 left-side `_x` DOFs (see "Scope confirmed" section). Arms and legs both covered by the mechanism argument; fix applied uniformly to all 8.
3. Whether the original (pre-Task-1) `left_right_sides_not_swapped` failure was a true positive for this bug — worth a follow-up check once a fix is in place: does the check still pass on a corrected clip? **Not yet re-verified.**
4. Whether to pause Stage B calibration until resolved — **moot now that the fix is in.**
5. **Open.** Whether to treat MJCF-mirrored or USD-non-mirrored as the "correct" convention to standardize on — the current fix canonicalizes the MJCF (per `CLAUDE.md`'s single-source-of-truth rule), which is the right call for this project's Genesis+MuJoCo backend. Deferred as a concern if/when the training env ever consumes the USD asset.
6. **Open (but deprioritized).** Whether/how to determine if anything in the real (not-yet-built) training path consumes `dps`/`dvs` as literal per-hinge PD targets. The fix is at the `get_motion_state` output layer regardless, so even if `dps` is consumed somewhere, the fix does not address it. This question remains for when the training env is built.
7. **RESOLVED (2026-07-11).** Re-ran against SOMA Uniform (now locally available) — see `2026-07-10-clip-admission-gate-results.md` Phase 4. Confirmed: `soma23_bones_seed_mini.pt` was already SOMA Uniform (float32-noise diff against a fresh Uniform BVH conversion of the same clip); the sign-fix continues to apply correctly and `left_right_sides_not_swapped` still PASSes post-fix. The re-run also surfaced and fixed an unrelated harness bug (`GenesisEvalSession` never pinned which motion Genesis actually replayed on a multi-motion `.pt`) that had been the real cause of the previously-recorded `load_fidelity`/`foot_slide` failures, not a corpus-variant issue.

## Provenance correction

An earlier version of this doc characterized `soma23_bones_seed_mini.pt` and its converter as an obscure/untested demo path with a small user base. That characterization is corrected: NVIDIA's own model card (added 4 days after our pin, `data/pretrained_models/motion_tracker/soma-bones/MODEL_CARD.md`) documents this exact motion file as the example asset for a real, released pretrained checkpoint. The more accurate framing (see section above) is that the asset is real and used, but validated by NVIDIA on IsaacLab only — not that it's obscure or unused.

## Confound found and retracted: the "fresh BVH conversion" test used the wrong BONES-SEED variant

NVIDIA's own docs (`nvlabs.github.io/ProtoMotions/getting_started/seed_bvh_preparation.html`, read 2026-07-10) state BONES-SEED ships **two BVH variants**: **SOMA Uniform** (standardized skeleton, shared across all motions) and **SOMA Proportional** (per-actor body proportions) — and explicitly instruct: *"Use SOMA Uniform — it matches the single `soma23_humanoid.xml` MJCF model that ProtoMotions uses."*

The user's downloaded corpus at `/home/annguyen/src/bones-seed/` contains **only `soma_proportional/`** (confirmed via `find`; no `soma_uniform` present, and this project's HF token has previously failed with a 401/gated-access error on the `soma_uniform` tarball in an earlier session — see `2026-07-09-soma-stack-spike-findings.md` Gate 1c). The "fresh BVH conversion" test earlier in this document (`walk_ff_loop_315_R_002__A235_M.bvh`, 100% same-sign result) used this Proportional variant.

**This retracts that specific test as clean confirmatory evidence** — feeding a per-actor-proportioned skeleton through a converter/rig built for a fixed-proportion skeleton is a genuine, independent confound, and that result should not be weighted as an independent confirmation until re-run against SOMA Uniform data.

**This does not retract the two strongest pieces of evidence, both variant-independent:**
1. The isolated single-joint render test (zero BVH/clip data — pure MJCF + MuJoCo/Genesis decomposition behavior).
2. The shipped `soma23_bones_seed_mini.pt`'s identical 100%-same-sign pattern on 3 real clips — very likely built from the *correct* (Uniform) variant per NVIDIA's own documented recommendation, since they authored that recommendation.

A bone/proportion mismatch would plausibly manifest as bone-length-invariance failures or generally distorted proportions, not a clean, structured, 100%-consistent left-side-only sign inversion replicated identically across every hinge tested — that specific signature is better explained by an axis-convention issue than a proportion mismatch, but this is inference, not proof, pending a clean re-test.

**Open action, not yet done:** re-run the fresh-conversion test against real SOMA Uniform BVH data once available (blocked on HF gated access, per Gate 1c) to remove this confound entirely.

## Attempted, abandoned: PyRoki SOMA→G1 retarget as an independent check

Considered running NVIDIA's `scripts/retarget_soma_to_robot.sh` (SOMA keypoints → PyRoki IK → Unitree G1) as a further check on a converted clip (`jog_ff_stop_270_R_002__A235_M`, SOMA Proportional, same confound as above). Got as far as: fresh isolated venv, PyRoki + JAX installed, pipeline running — then CPU-only JAX OOM'd (~87GB alloc) on the trajectory-optimization solve, and getting CUDA-accelerated JAX working hit slow/backtracking `pip` dependency resolution on unpinned `nvidia-*-cu12` wheels.

Abandoned per user decision, on both cost and value grounds: the retarget pipeline's keypoint input (`extract_retargeting_input_keypoints_from_packaged_motionlib.py --skeleton-format soma`) is `rigid_body_pos` — 3D world positions computed via forward kinematics from the already-buggy `dof_pos` — not a re-derivation from the source BVH's raw rotations. A visibly-broken G1 knee would only reconfirm that the FK'd 3D positions are spatially wrong (already established quantitatively above, across legs, arms, and multiple clips), not exercise an independent mechanism. Not pursued further; no changes made to `pyroki_env`/`pyroki` clone left at `/home/annguyen/src/pyroki_env` and `/home/annguyen/src/pyroki` (untracked, outside the repo — safe to delete, not cleaned up as part of this session).

## On-disk correction (Phase 1)

The on-disk correction (`knockout/motion/left_x_correction.py`) negates left-side `_x` on `lrs` (the driving field for `get_motion_state`) plus `dps`/`dvs` (the exact-frame path), and **leaves `gts`/`grs` unchanged** to exactly match the validated runtime patch in `knockout/eval/soma23_motion.py`.

Whether the mimic **body-tracking** reward (`ref_state.rigid_body_*` from `gts`/`grs`) needs those global body trajectories corrected is **unverified**. That question is gated by the short-probe visual result (150-epoch stand readiness probe), not resolved here.
