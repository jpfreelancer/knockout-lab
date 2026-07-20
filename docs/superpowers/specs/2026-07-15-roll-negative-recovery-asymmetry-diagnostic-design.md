# Roll-negative recovery asymmetry — diagnostic (design)

Date: 2026-07-15
Status: **EXECUTED & RESOLVED — verdict H2 (clip-pose asymmetry)** (investigation only — no training
run, no ledger row). See "Findings & verdict (2026-07-15, executed)" at the end.
Builds on: `stand_short_probe_idle_hands_on_back_rsi_v1` / `rsi_v2` reference-centered margin reads.
Supersedes for decision purposes: nothing — this settles the PASS/defer/fix decision that has
cycled across rsi_v1 → rsi_v2 without resolution.

## The one question this settles

Under the **corrected `reference_body` margin frame**, negative-roll recovery is the
**consistently hard side**: rsi_v1 fails roll ±10 (both); rsi_v2 (roll init widened 0.1→0.2)
fixes `roll_+10` (gt 0.150, success 1.0) but **`roll_-10` still fails** (gt 1.055, success 0).
A **symmetric** init widening under a **symmetric, fair** eval produced an **asymmetric** result.

> Is `roll_-10` failure a **rig/control left-right asymmetry** (H1, rig layer — must fix before
> any downstream phase), a **reference-pose asymmetry in the clip** (H2, data layer — legitimate,
> not a bug), or a **single-short-probe policy-basin artifact** (H3, low stakes — safe to defer)?

The decision — declare a scoped Phase-2 PASS and move on, vs. fix a rig bug first — rests on which
hypothesis the evidence supports. **No new training run is required to answer it.**

## Grounding (established, do not re-litigate)

- **The old world-frame asymmetry was an eval artifact** — proven in
  `docs/superpowers/archive/specs/2026-07-12-margin-roll-asymmetry-investigation.md`: world-fixed ±roll on a
  ≈16.8° leaned spawn added/cancelled the clip lean, so the v1/v2 `roll±` table was invalid for
  directional reads. **This diagnostic does NOT reopen that** — rsi_v1/v2 use `reference_body`
  (clean `pg` 0.057, geodesic-fair kicks about the reference), where that artifact is removed.
- **The asymmetry persists under the corrected frame** and is **consistent across runs**
  (negative-roll is the hard side in both rsi_v1 and rsi_v2) — consistency across two from-scratch
  runs already argues **against** pure stochastic/seed noise (weakens H3 before we start).
- **Project has a left-right prior:** `docs/superpowers/specs/2026-07-10-soma23-left-side-dof-sign-bug-findings.md`
  documents a left-`_x` DOF sign defect and an on-disk left-`_x` correction pipeline. A residual or
  clip-specific gap in that correction is a **concrete H1 candidate** (label: hypothesis, not fact).
- **Clean tracking is solved and not in question** (det gt 0.067–0.078, success 1.0, upright visual).
  This diagnostic is only about the recovery-basin asymmetry.

## Hypotheses (mutually exclusive enough to decide on)

| ID | Hypothesis | Layer | Consequence if true |
|---|---|---|---|
| **H1** | Rig/control left-right asymmetry (e.g. residual left-`_x` sign, asymmetric contact/geometry) | **Rig** (highest leverage) | **Blocks Phase 2 and all downstream** — walk/combat inherit it; fix now at the cheapest rung |
| **H2** | The idle_hands_on_back reference pose is itself left-right asymmetric (staggered stance / arms-on-back load), so an asymmetric roll basin is legitimate | **Data / clip** | Not a bug; decide if idle-clip choice matters for the product — scoped PASS or clip swap, no rig work |
| **H3** | Single-clip / single-seed / under-training policy-basin artifact | **Optimizer / policy** (lowest leverage) | Low stakes — safe to declare scoped PASS and defer; optionally revisit via broader init later |

## Discriminating experiments (all no-train; CPU or single-env Genesis)

Record every artifact under `runs/eval/roll_asymmetry_diagnostic_2026-07-15/`.

### E1 — Policy-free passive response to ±roll spawn (isolates rig+pose from policy)

Spawn the **reference pose** offset by `compose_reference_root_kick(±δ, axis="roll")` for
δ ∈ {5,10,15}°, then step with **zero action** (PD holding default targets) for ~200 steps on
Genesis. Log per-step `projected_gravity_horizontal` and root height for `+δ` vs `−δ`.

- **Reuse:** `knockout.eval.margin_eval.compose_reference_root_kick` (the exact eval operator) +
  the zero-action stepping pattern; adapt `tools/eval/investigate_margin_asymmetry.py` (currently
  hardcoded to `idle_loop_v2` + mean-action) into a checkpoint-agnostic, zero-action variant.
- **Read:** if the passive `|pg|(t)` trajectories for `+δ` and `−δ` are **mirror-equal** (within a
  small band), the rig+pose are symmetric → asymmetry is downstream (policy) → points **H3**.
  If they **differ**, the rig or the pose is asymmetric → **H1 or H2** (E2 disambiguates).

### E2 — Reference-pose left-right symmetry (isolates clip pose = H2 from rig = H1)

Read frame-0 (and a few frames) of the clip **directly from MotionLib** (no env) and quantify
left-right symmetry:

- Foot/hand body XY offsets: `|Left* − mirror(Right*)|`.
- Per-DOF left vs right at the reference pose (`Left*` vs `Right*` joint angles under the sagittal
  mirror convention).
- Lateral CoM offset from the support midline.
- **Reuse:** `tools/eval/check_clip_root_lean.py` pattern (`MotionLib.get_motion_state_exact_frame`),
  extended to body positions and L/R DOF pairs. Motion file:
  `runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt`.
- **Read:** pose materially asymmetric → **H2** explains E1; the roll basin asymmetry is legitimate,
  **not a rig bug**. Pose symmetric but E1 asymmetric → **H1** (rig/sim).

### E3 — Left-`_x` correction integrity on THIS clip (targeted H1 probe)

- Confirm the left-`_x` correction is actually applied to this clip: provenance sidecar
  (`stand_motion.pt.provenance.json` — `correction_algo`, digests) **and** that
  `resolved_configs.pt` for rsi_v1/v2 loaded the corrected artifact (no legacy runtime double-path).
- Targeted signature check: for a nominally symmetric idle, compare left vs right leg/hip `_x` DOFs
  at the reference frame; a sign/magnitude mismatch is the H1 smell.
- **Read:** correction missing/mismatched, or L/R `_x` inconsistent on a symmetric pose → strong
  **H1** (rig-layer fix required). Correction valid + `_x` consistent → H1-via-sign-bug weakened.

### E4 — Cross-checkpoint consistency (free; isolates H3)

Tabulate `roll_-10` vs `roll_+10` (gt, success) from the **existing** rsi_v1 and rsi_v2
`margin_report.json` (already on disk). No new run.

- **Read:** negative-roll consistently the hard side across both checkpoints → **rules out pure
  stochastic H3**. If the failing side were inconsistent run-to-run, H3 would be live. (Current data
  already points consistent — E4 formalizes it.)

## Decision rule (the point of the diagnostic)

| Evidence pattern | Verdict | Action |
|---|---|---|
| E1 asymmetric **and** E2 pose symmetric (E3 confirms rig/`_x` smell) | **H1 — rig bug** | **Do NOT declare PASS.** Open a rig-layer fix spec; re-derive after fix. Blocks downstream. |
| E1 asymmetric **and** E2 pose asymmetric | **H2 — clip pose** | Not a bug. Decide product relevance; declare **scoped PASS** (clean tracking + ±5° recovery) or swap to a symmetric idle clip. No rig work. |
| E1 symmetric (rig+pose fine) but policy fails `roll_-10` | **H3 — policy basin** | Low stakes. Declare **scoped PASS** and move on; optionally revisit via fuller `reset_noise` block later (post-run analysis Proposal 2). |

Any verdict **ends the back-and-forth**: it either promotes the issue to a real rig fix (caught now
at the cheapest rung, not inside combat) or clears stand to a **defensible, scoped** PASS with the
asymmetry's cause on record.

## Out of scope (explicitly)

- **Any training run** (this is diagnosis, not a retrain — no rsi_v3, no BeyondMimic swap here).
- Reward coef/shape changes.
- Declaring PRD Phase 2 exit as a *blanket* PASS — the most this can license is a **scoped** PASS
  (clean tracking + ±5° recovery + a named, understood ±10° roll-negative caveat).
- Edits under `third_party/ProtoMotions/`.

## Artifacts

| Path | Contents |
|---|---|
| `runs/eval/roll_asymmetry_diagnostic_2026-07-15/passive_roll/` | E1 zero-action ±roll `|pg|(t)` trajectories + summary JSON |
| `runs/eval/roll_asymmetry_diagnostic_2026-07-15/pose_symmetry.json` | E2 foot/hand XY, L/R DOF pairs, lateral CoM |
| `runs/eval/roll_asymmetry_diagnostic_2026-07-15/correction_integrity.json` | E3 provenance + L/R `_x` check |
| `runs/eval/roll_asymmetry_diagnostic_2026-07-15/cross_checkpoint.json` | E4 rsi_v1 vs rsi_v2 roll± table |

## Records

- **Not a ledger row** (`docs/run-ledger.md` is training runs only). Findings + verdict are written
  back into this spec and, if a rig fix results, into a new fix spec.
- If the verdict is a generic, reusable lesson (e.g. "symmetric init + fair eval → asymmetric
  recovery implies a system asymmetry, diagnose before advancing a phase"), add it to
  `docs/lessons-learned.md` — project-agnostic, no run IDs.

## Next step after approval

Invoke **writing-plans** → `docs/superpowers/plans/2026-07-15-roll-negative-recovery-asymmetry-diagnostic.md`
(checkpoint-agnostic zero-action probe → pose-symmetry reader → correction-integrity check →
cross-checkpoint table → decision-rule verdict written back here).

---

## Findings & verdict (2026-07-15, executed)

All four experiments ran with no new training. Artifacts under
`runs/eval/roll_asymmetry_diagnostic_2026-07-15/`. **Verdict: H2 — the reference clip pose is
genuinely left-right asymmetric.** H1 (rig/`_x` sign bug) and H3 (stochastic) are both ruled out.

### E4 — cross-checkpoint consistency (`cross_checkpoint.json`)

| cond | rsi_v1 gt / succ | rsi_v2 gt / succ |
|---|---|---|
| roll_-10 | 1.088 / 0 | 1.055 / 0 |
| roll_+10 | 1.147 / 0 | 0.150 / 1 |
| roll_-15 | 1.098 / 0 | 1.077 / 0 |
| roll_+15 | 1.170 / 0 | 1.080 / 0 |

`roll_-10` fails in **both** from-scratch runs; widening roll init fixed `roll_+10` only. Negative-roll
is the **consistently hard side** → **pure stochastic H3 ruled out**.

### E2 — reference-pose symmetry (`pose_symmetry.json`)

Body positions from the stored `gts` (the physically-correct global trajectory), root-local frame,
**X = lateral (verified: `LegX` +0.100 / −0.101)**:

- **Foot support base is asymmetric:** `LeftFoot` 0.100 m from midline vs `RightFoot` 0.198 m —
  the right foot is planted ~2× wider; base asymmetry 0.103 m (`ToeBase` mirrors this).
- **Leg DOFs differ L/R:** `Leg_x` Δ0.12, `Leg_y` Δ0.11, `Leg_z` Δ0.18, `Shin_x` Δ0.13 rad.
- The clip is a **staggered / asymmetric idle stance**, not a symmetric two-foot-square stand.

### E3 — correction integrity (`correction_integrity.json`)

- Clip carries provenance `correction_algo=left_x_sign_v1+subset_v1`; **file digest matches
  `corrected_digest`** (`fc0bafa7…`).
- The left-`_x` correction is applied **exactly once end-to-end**: baked `CorrectionMode.ON_DISK`
  for both training and eval; `factory.load_training_motion_lib` verifies the digest and the harness
  does **not** re-apply the runtime adapter on a provenance'd clip (and raises on any
  double-correction attempt). The on-disk correction leaves `gts`/`grs` unchanged by design (only the
  local-rotation→DOF decomposition was wrong-signed).
- **Spawn-vs-target cross-check (E1 by-product):** the Genesis-spawned physical stance from the
  baked-corrected DOFs (`LeftFoot_lat +0.100`, `RightFoot_lat −0.198`) reproduces the stored `gts`
  to ~5 mm. If a sign bug or double-correction were live, the spawned legs would diverge from the
  physically-correct `gts`; they don't. → **H1 (rig/`_x` sign) ruled out.**

### E1 — policy-free passive ±roll (`passive_roll/passive_roll_report.json`)

Deterministic reference spawn + reference-body kick (`compose_reference_root_kick`), then **zero
action** driving pure `simulator.step` physics (post-physics termination skipped, so the mimic MDP and
the policy are both out of the loop). All conditions topple (fixed PD can't balance — expected); the
signal is the **directional asymmetry**:

| amp | +δ min root h | −δ min root h | Δ | mirror-equal |
|---|---|---|---|---|
| 5° | 0.136 | 0.132 | 0.004 | yes |
| 10° | 0.120 | 0.059 | 0.060 | **no** |
| 15° | 0.121 | 0.060 | 0.061 | **no** |

Negative-roll falls **harder** (root drops ~2× lower) at ±10/±15° under **pure passive dynamics, no
policy** → the asymmetry is in the **rig+pose**, on the **same side the policy fails**. Combined with
E2/E3: the rig itself is symmetric and correction-clean, so the asymmetric basin is caused by the
**asymmetric reference pose** (wider right foot / staggered legs shifts the support polygon so the
negative-roll direction has less margin).

### Decision rule applied

E1 **asymmetric** and E2 **pose asymmetric** (E3 confirms correction integrity, no `_x` smell) →
**H2 — clip pose.** Not a bug; **no rig work**. This licenses at most a **scoped Phase-2 PASS**:
clean tracking (det gt 0.078, success 1.0, upright visual) + symmetric ±5° roll recovery + a **named,
understood caveat**: ±10° roll-negative recovery is limited by the idle clip's asymmetric stance, not
a rig/optimizer fault. Product decision (accept the scoped PASS vs. swap to a symmetric idle clip
before combat phases) is now an **informed** choice, not a blocked one.

**This ends the rsi_v1 → rsi_v2 back-and-forth:** the residual roll-negative gap is a property of the
chosen reference motion, reproducible without any policy, and does not indicate a defect to fix in the
rig or the training recipe.

### Product decision (2026-07-15): scoped PASS accepted

Phase 2 (stand) is declared **CLAIMED, scoped** on `stand_short_probe_idle_hands_on_back_rsi_v2` —
clean tracking + visual PASS + symmetric ±5° roll/pitch recovery, with `roll_-10`/`roll_-15` recorded
as a named, understood clip-pose caveat rather than a blocking defect. Rationale: the asymmetry is
clip-specific and fully diagnosed (not systemic), and the idle clip is not the reference motion carried
into walk/run/combat phases, so the caveat does not propagate forward unchanged. Recorded in
`docs/run-ledger.md` (`stand_short_probe_idle_hands_on_back_rsi_v2` row + Decisions). Next work moves
to Phase 3 (walk/run) motion selection, not another stand retrain.
