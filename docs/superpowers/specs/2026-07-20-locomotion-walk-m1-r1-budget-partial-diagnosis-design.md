# Locomotion Walk M1 — R1 budget-partial diagnosis & next-run proposals (design)

**Date:** 2026-07-20
**Status:** Design (for review)
**Owner:** ML / training
**Phase:** PRD Phase 3 (Walk) / pipeline Stage C — M1 re-attempt (post-R1)
**Builds on:** `walk_ff_start_180_A237_M_v2` (**R1 — PARTIAL**: budget axis confirmed, `eval/gt_error/mean`
2.45 → **0.66** across 5,000 epochs, still descending at the ceiling, gate 0.45 **not cleared**).
**Parent design:** `docs/superpowers/specs/2026-07-17-locomotion-walk-m1-survival-without-tracking-diagnosis-design.md`
(H1/H2/H3 hypotheses, D1 reachability diagnostic, decision-rule fork). This spec **continues** that one
with R1's outcome — it does **not** reopen the BeyondMimic-verbatim discipline or the M1 scope.
**Rerun plan executed:** `docs/superpowers/plans/2026-07-17-locomotion-walk-m1-rerun.md` (D1 → R1 → gates).

---

## The one question this settles

R1 fired the full-budget BeyondMimic-verbatim re-run the 2026-07-17 plan authorized (operator override of
the strict D1 `unreachable` verdict — see §Grounding). It produced a policy whose deterministic-equivalent
`eval/gt_error/mean` fell from the v1 survival floor of **2.45 m to 0.66 m** — a **73% reduction** — and
whose curve was **still descending** (negative slope over the final ~700 epochs) when the 5,000-epoch budget
ceiling truncated it, short of the **0.45 m** gate. This is neither of the plan's two enumerated outcomes
("cliff to <0.45 → claim exit" or "flat through 5,000 → budget exonerated, STOP").

> The un-reached-vs-un-reachable fork is **settled** (budget; the clip is followable). The open question is
> now narrower and about **how to buy the next run more cheaply** — R1 burned ~2,400 epochs stuck at the
> survival optimum before the tracking basin formed. Close the residual 0.66 → 0.45 gap by: **more of the same
> budget** (H1 extended); **attacking the survival optimum's structure directly** so the plateau never forms —
> an **early-termination backstop on reference deviation** (the DeepMimic "ET" that Stand's recipe had and
> BeyondMimic dropped) or a **behavior-cloning / transfer warm-start** that places the policy near the tracking
> basin at init; **removing the early-training suppression** via a DR/push warm-up (H3); or accepting ~0.45–0.5
> as a **clip-specific floor** (H2-residual). Along-clip RSI is already verbatim, so it is not itself a lever.
> And how do we commit that run without an open-ended "one more run" compute sink?

**No single lead recommendation** (founder's call at plan time). Five proposals, confidence-ranked by
mechanism strength per `post-run-analysis.md` §4, are laid out in §6. A new pre-committed tripwire (§7) bounds
whichever run fires.

---

## Grounding (established from artifacts; do not re-litigate)

All values read directly from run artifacts in the 2026-07-20 post-run analysis:
`runs/walk_ff_start_180_A237_M_v2/lightning_logs/version_0/events.*` (TensorBoard scalars),
`runs/walk_ff_start_180_A237_M_v2/resolved_configs.yaml`,
`runs/eval/walk_short_probe_walk_ff_start_180_A237_M_v1/deterministic_eval.json`,
`runs/eval/walk_m1_reachability_diagnostic_2026-07-17/reachability_report.json`,
`third_party/ProtoMotions/examples/experiments/mimic/mlp_bm_l2c2.py`.

- **R1 config-wired, single variable, verbatim recipe.** `resolved_configs`: `training_max_steps=163,840,000`
  (= 5,000 × 1,024 × 32), `num_envs=1024`, `num_steps=32`, `batch_size=16384`, `num_mini_epochs=2`,
  `init_start_prob=0.2`. Only `training_max_steps` differs from v1 (10× the 500-epoch / 16.38M-step budget).
  Motion digest matches; `gate_version=locomotion_readiness_v1`.

- **The primary metric moved and was still moving — NOT flat.** `eval/gt_error/mean` trajectory (100 eval
  points, cadence 50): flat ~1.80 (ep 50–250) → **rises to 2.45** (ep 300–500, settling into the same
  degenerate survival pose v1 died at) → slow plateau 2.45 → 2.28 (ep 500–2700) → **monotonic descent**
  2.15 → 1.5 → 1.0 → **0.659** (ep 2750–5000). Final 0.659 @5000; min **0.652** @4800; slope still negative
  at the ceiling (0.83 @4300 → 0.66 @5000, noisy). This is a late-forming tracking basin, not a plateau.

- **Corroborating metrics confirm real pose tracking, not a farmed scalar.** Over the same run:
  `relative_body_pos/mean` 1.29 → **0.591**; `max_joint_error/mean` 2.64 → **1.04**; `gr_error/mean`
  1.28 → **0.53**. Joint-, rotation-, and body-position errors fell in lockstep — genuine gait tracking, not
  global-translation gaming.

- **Optimizer/critic health clean throughout — layer is NOT optimizer.** `critic/explained_variance` **0.99**
  (last 0.9888); `actor/std_mean` 0.055 → 0.063 (**+0.008**, no σ-creep); `actor/approx_kl` 0.016 (max 0.021).
  `info/episode_length` 22 → 104 of 167 frames (health signal, not objective — still falls mid-clip).

- **In-training eval == deterministic-equivalent (cross-checked).** On v1, the in-training `eval/gt_error/mean`
  last value (2.4537) matched the post-hoc deterministic `eval_checkpoint.py` number (2.4542) to 4 decimals.
  R1's in-training 0.659 is therefore trustworthy as ≈the deployable number — **but** R1's explicit
  deterministic eval was never run (see §5), so 0.659 is a strong estimate pending confirmation, not a
  recorded gate result.

- **D1 `unreachable` was driven by a non-diagnostic metric; R1 empirically refutes H2.** The D1 report
  (`reachability_report.json`) returned `verdict=unreachable` on `fell=true` (`max_anchor_height_error=0.333`
  > 0.25) and `mean_gt_error=198.11 m`. The 198 m is **not diagnostic** — open-loop PD joint-tracking
  accumulates unbounded global XY drift (the 2026-07-17 D1 write-back already flagged this). The diagnostic
  relative floor was **0.428** (already under 0.45), contacts all valid (present; 88 L / 97 R planted frames;
  8 alternation switches). R1's 73% closed-loop descent is direct proof the clip **is** dynamically
  followable — **H2 (un-reachable) is refuted.**

- **Along-clip reference-state init is already verbatim.** `mlp_bm_l2c2.py:190` sets
  `MimicMotionManagerConfig(init_start_prob=0.2)` → 20% start / **80% RSI along the clip** during training
  (the `init_start_prob=1.0` at line 403 is an inference-only override). R1's `resolved_configs` confirms
  `0.2`. The ~2,400-epoch survival plateau formed **despite** verbatim along-clip RSI — so "add RSI" is not an
  available lever, and the early suppression mechanism, if any, is the **DR/push** load (see H3).

- **Not comparable to Stand; still run 1-and-2 of locomotion, not a ≥3-run flat slope.** Termination
  (`anchor_height_error`, no `tracking_error` termination) and recipe (BeyondMimic) differ from Stand.
  R1 is the second walk run and the metric is *descending*, so this is **not** a macro wrong-approach verdict.

---

## Hypothesis verdict update (vs. 2026-07-17)

| ID | Hypothesis | 2026-07-17 status | **R1 verdict** |
|---|---|---|---|
| **H1** | Basin **un-reached** — budget below what BeyondMimic needs to climb past the trivial upright optimum. | favored | **CONFIRMED as the correct axis.** 10× budget produced a 73% descent with a late tracking cliff (~ep 2700). Gap remains only because 5,000 epochs truncated a still-descending curve. |
| **H2** | Basin **un-reachable** — `soma23` cannot follow the clip / corrupt contact labels. | de-risk before compute | **REFUTED.** R1's closed-loop descent + valid contacts. A **residual** clip-ceiling variant (~0.45–0.5 floor) survives only as the §6-⑤ exploratory pivot. |
| **H3** | Basin **suppressed** — DR/push inflate the upright-brace return early, before the gait basin forms. | exploratory pivot | **LIVE SECONDARY.** The ~2,400-epoch plateau (ep 300–2700) burned ~half the budget at the survival optimum *despite* verbatim along-clip RSI — consistent with DR/push suppression. This is the mechanism behind §6-④. |

**Net:** the failure layer is confirmed **budget/optimizer (H1)**, with **init/perturbation (H3)** as the live
efficiency lever and a **clip-residual (H2′)** as the exploratory backstop. The reward layer remains untouched
and out of bounds (CLAUDE.md). R1's plateau also exposes a **structural lever independent of H1/H3**: the
survival optimum exists at all only because BeyondMimic has **no reference-deviation termination** (unlike
Stand, whose tracking-error termination forced its cliff at ~ep 200) — §6-② proposes restoring that
early-termination backstop, and §6-③ a warm-start that side-steps the optimum entirely. Both are
termination/init-layer changes, **not** reward edits.

---

## The escaped-fork finding (surfaced, not decided unilaterally)

The 2026-07-17 plan's decision table enumerated two R1 outcomes: (a) `gt_error` cliff to <0.45 → claim M1
exit; (b) `gt_error` flat through 5,000 → budget exonerated, STOP, surface R2. R1 produced **neither** — a
73%-and-still-descending curve short of the gate. Per CLAUDE.md §4 and the plan's own "plan-altering findings:
STOP and surface" clause, this is recorded here as a decision returned to the founder rather than resolved by
firing another run. The plan's pre-committed tripwire ("exactly one properly-budgeted R1, no one-more-run at
same scale") assumed a **flat** metric; its triggering premise is not met, so §7 defines a **new, stricter**
tripwire rather than silently reusing the retired one.

Two process facts also surfaced (both addressed in §5):
1. R1's post-training gate ladder is **incomplete** — only `visual/{front,side}.mp4` were rendered; no
   `deterministic_eval.json`, `training_quality.json`, or `margin/`.
2. There is **no ledger row** for `walk_ff_start_180_A237_M_v2`.

---

## §5 — Prerequisite: close out R1's gate ladder (blocks any next run)

R1's deployable number and ledger trail must be **recorded, not inferred**, before the next run is authorized.
This is in-scope work for the implementation plan and is a hard prerequisite:

1. **Deterministic eval** — `tools/eval/eval_checkpoint.py --checkpoint runs/walk_ff_start_180_A237_M_v2/last.ckpt
   --gate-profile locomotion_readiness_v1` → `runs/eval/walk_ff_start_180_A237_M_v2/deterministic_eval.json`.
   Confirms the ≈0.66 estimate as the recorded deployable `eval/gt_error/mean` (Genesis backend asserted).
2. **Training-quality (advisory)** — `check_training_quality.py` → `training_quality.json` (EV / σ-drift bands).
3. **Margin** — existing orientation-kick harness → `margin/margin_report.json` (record band; do not widen
   `reset_noise` here).
4. **Visual gate (human)** — verdict on the already-rendered `visual/{front,side}.mp4`: does it walk, or is it
   an upright-in-place / foot-skate survival pose? Record PASS/FAIL. (Metric 0.66 > 0.45 already precludes an
   exit claim regardless; the visual verdict characterizes the *failure mode* for the next run.)
5. **Ledger row** — append one **PARTIAL** row + Decisions block for `walk_ff_start_180_A237_M_v2` to
   `docs/run-ledger.md`, same shape as the v1 entry, citing Genesis artifacts.

---

## §6 — Next-run proposals (five, confidence-ranked; no single lead)

Confidence tracks **mechanism strength**, never reference-similarity, and is **not** a recommendation to fire
(founder chooses). **Pre-proposal exploitable-optimum characterization** (hard gate, `post-run-analysis.md` §4):
the only termination is `fall = anchor_height_error > 0.25 m` (no tracking-error termination); return ∝ episode
length; the highest-return no-tracking behavior is an upright brace at reference anchor height, which
out-returns a partially-formed gait until enough tracking gradient accumulates. R1 proved this optimum is
**escapable** (break-out ~ep 2700) — each proposal below names which element of this characterization it moves.

### ① HIGH — Extend the budget (same axis that produced the 73% descent)
- **Change (one variable):** `agent.training_max_steps` raised to ~8,000–10,000-epoch equivalent
  (e.g. 262,144,000–327,680,000 = {8000,10000} × 1024 × 32). Everything else verbatim.
- **Resume vs. fresh (call out in plan):** resuming `walk_ff_start_180_A237_M_v2/last.ckpt` preserves the
  descent but **resume ignores `--overrides`** — the raised `training_max_steps` must be confirmed present in
  the resumed `resolved_configs.pt` or the run will stop at 5,000 again. A fresh from-scratch run at the higher
  budget is cleaner for single-variable attribution but re-pays the ~2,400-epoch plateau (~6 h). Plan picks one
  and asserts the config.
- **Mechanism:** does not change the objective; buys more samples to continue descending the already-forming
  tracking basin past the truncation point.
- **Move / stay stable:** `gt_error` continues below 0.66 toward 0.45; EV, σ, KL stay in R1's healthy bands.
- **Success criterion:** recorded **deterministic** `eval/gt_error/mean < 0.45` **and** visual walk with no
  foot-skate.
- **Risk / false-green:** could asymptote at 0.45–0.5 → then the residual is a clip ceiling (pivot to ⑤); an
  open-ended budget is the compute-sink risk §7's tripwire exists to bound. The in-training metric is
  deterministic-equivalent but the explicit deterministic + margin gates (per §5) must still run — a green
  in-training scalar does not certify the deployable policy.

### ② HIGH mechanism (approval-gated) — Early-termination backstop on reference deviation
- **Change (one variable):** add a reference-deviation early termination to the BeyondMimic env — terminate the
  episode when tracking error exceeds a threshold (e.g. `relative_body_pos` or `max_joint_error` past a band),
  alongside the existing `anchor_height` fall. The threshold is **derived from the clip's reachable band**
  (e.g. D1's 0.428 relative floor), not hand-tuned for performance.
- **Mechanism:** directly removes the *"farm episode length with an upright brace"* element of the characterized
  optimum — an off-track brace terminates early, so return can only be accumulated by tracking. This is the
  DeepMimic **RSI + ET** recipe, and precisely the termination Stand's plain-Mimic recipe **had** (it forced the
  tracking cliff at ~ep 200) and that BeyondMimic dropped. Strongest mechanism for the plateau: it eliminates
  the plateau's *cause* rather than outlasting it (①) or reducing its depth (④).
- **Layer note:** this is a **termination / MDP-structure change, NOT reward hand-tuning** — `post-run-analysis.md`
  §4 classes it as a distinct, higher-leverage layer; the BeyondMimic reward set stays verbatim. It **is** a
  deviation from BeyondMimic-verbatim and must be surfaced/approved (CLAUDE.md).
- **Move / stay stable:** plateau collapses (Stand-like break-out within a few hundred epochs); EV/σ/KL stay in
  R1's healthy bands; final `gt_error < 0.45` at a fraction of R1's budget.
- **Success criterion:** tracking cliff before ~ep 500 **and** recorded deterministic `gt_error < 0.45` **and**
  visual walk, no foot-skate.
- **Risk / false-green:** a **too-tight** threshold over-terminates — no episode survives long enough to learn
  (the mirror failure); the threshold must be derived from the reachable band and validated on a short probe
  first. Confidence is high on *mechanism* but gated on approval + threshold calibration.

### ③ MEDIUM — Behavior-cloning / transfer warm-start
- **Change (one hypothesis, coupled):** initialize the policy near the tracking basin *before* PPO — either
  (a) supervised behavior-cloning on the reference actions for a few epochs then RL-finetune, or (b) warm-start
  from the trained Stand policy (shared upright prior). BC targets are already available: the open-loop BM-PD
  action inverse in `knockout/eval/reachability.py::bm_action_from_dof_targets`.
- **Mechanism:** places the policy's initial parameters inside/near the tracking basin so PPO does not have to
  *discover* it by exploration from the survival optimum — the plateau is **skipped**, not escaped. Moves the
  "starts at the degenerate optimum" premise of the characterization.
- **Move / stay stable:** no ~2,700-epoch plateau (tracking present from the first eval points); reward,
  termination, RSI, and DR all verbatim.
- **Success criterion:** `gt_error` descending from early epochs (no plateau) **and** recorded deterministic
  `gt_error < 0.45`.
- **Risk / false-green:** open-loop PD BC targets are imperfect (D1 showed open-loop diverges), so BC only
  **seeds** — a distribution-shift / distillation gap can regress the policy on RL handoff (student worse than
  the seed). Adds a pretraining stage outside the pure-PPO reference (a pipeline change, though not a reward
  change).

### ④ MEDIUM — DR/push warm-up curriculum (recipe deviation — requires founder approval)
- **Change (one hypothesis, coupled):** ramp the BeyondMimic domain-randomization + push load from
  reduced/zero at training start to full by a set epoch, leaving reward, RSI (`init_start_prob=0.2`), net, and
  LR verbatim. This is the 2026-07-17 **H3 / plan R2** deviation.
- **Mechanism:** the ~2,400-epoch plateau formed *despite* verbatim along-clip RSI, so the early suppression is
  the DR/push load inflating the upright-brace return before a gait exists; a warm-up lets the gait basin form,
  then ramps robustness back. Moves the "early return of the survival brace" element of the characterization.
- **Move / stay stable:** the plateau shortens (tracking break-out well before ~ep 2700); final robustness
  (margin band) recovers to ≥ R1's once DR is ramped back in.
- **Success criterion:** break-out before ~ep 1000 **and** deterministic `gt_error < 0.45` **and** margin band
  not worse than R1's at equal budget.
- **Risk:** it is a **recipe deviation from BeyondMimic-verbatim** — must be surfaced and approved (CLAUDE.md);
  a curriculum schedule is a new tunable surface (schedule shape, ramp epochs) that invites exactly the
  reference-derived-knob-rotation failure `post-run-analysis.md` §4 warns against. Confidence is Medium, not
  High, because it trades a proven-verbatim path for an unproven schedule to save compute.

### ⑤ LOW / exploratory — Re-curate / segment the walk clip (MACRO pivot if ①–④ stall)
- **Change:** admit a cleaner or slower single-walk segment (shorter cycle, lower peak velocity) via the
  existing clip-admission path; restart M1 on it.
- **Mechanism:** even open-loop D1's relative floor was **0.428** — razor-thin under the 0.45 bar — hinting the
  clip's dynamic demand sits near the rig's trackability edge, so a trained policy may asymptote around
  0.45–0.5. If ① plateaus above the gate, the residual is a **clip property** (same pattern as the Stand
  roll-asymmetry finding: clip-specific, not a rig/optimizer defect), and only a different clip lowers it.
- **Success criterion:** the new clip's D1 relative floor sits comfortably below 0.45 **and** an R1-scale run
  clears the gate.
- **Risk:** re-admission + restart cost; only justified once ① has exhausted budget as the explanation — firing
  it first would abandon a proven-descending run prematurely.

---

## §7 — New pre-committed tripwire (higher bar, replaces the retired one)

Whichever proposal fires is a **new single-variable run** with its stop rule declared **before launch**:

- **Budget run (①):** STOP at the chosen ceiling (≤10,000 epochs). Declare success = recorded deterministic
  `gt_error < 0.45` + visual walk. Declare failure = **flattened slope** (Δ`gt_error/mean` over the last
  10 eval points < 5% of its value) sustained before the ceiling **or** ceiling reached at ≥0.45 → **STOP,
  do not extend budget again** → the residual is not budget → pivot to ②/③ (with approval) or ⑤.
- **Early-termination run (②):** requires prior approval of the deviation, and a **short calibration probe**
  confirming the threshold does not over-terminate. Success = tracking cliff before ~ep 500 + deterministic
  `gt_error < 0.45`. Failure = over-termination (episodes die before learning) **or** no cliff at the calibrated
  budget → STOP; recalibrate the threshold **once**, else revert to verbatim and pivot to ⑤.
- **Warm-start run (③):** Success = no plateau + deterministic `gt_error < 0.45`. Failure = RL handoff regresses
  below the BC seed (distillation gap) → STOP, revert to verbatim.
- **Curriculum run (④):** requires prior founder approval of the recipe deviation. Same success bar. Failure =
  no earlier break-out than R1 **or** final margin worse than R1 → STOP, deviation not justified → revert to
  verbatim, pivot to ⑤.
- **No "one more run" at any scale** without a written verdict against these criteria first. The old tripwire's
  flat-metric premise is retired; this one is defined against slope and a hard epoch ceiling.

---

## §8 — Scope

**In scope (→ implementation plan):**
- §5 R1 gate-completion (deterministic eval, training-quality, margin, visual verdict) + R1 PARTIAL ledger row.
- This diagnosis write-up as the recorded post-run analysis (not a ledger row).
- The five §6 proposals as the decision surface + the §7 tripwire.

**Out of scope (do not do here):**
- **Choosing which proposal fires** — that is the founder's call, made against §6/§7 at plan time.
- **Any reward coef / shape edit** — BeyondMimic tracking set is verbatim and out of bounds (CLAUDE.md); a flat
  or plateaued metric is never a reason to touch it. (The §6-② early-termination and §6-③ warm-start levers are
  **termination / init-layer** changes, explicitly not reward edits.)
- Firing ② or ④ without explicit approval of the recipe deviation.
- M2 (walk+run+turn repertoire), combat stages, and phase-sampled gait-margin harness work.
- Widening `reset_noise` / margin curriculum (a later single-variable run only if tracking already passes).

---

## Next step after approval

Invoke **writing-plans** → `docs/superpowers/plans/2026-07-20-locomotion-walk-m1-r1-gates-and-next-run.md`:
§5 gate-completion + ledger (unconditional prerequisite) → founder selects ①–⑤ against §6/§7 → the selected
single-variable run with its pre-committed tripwire → post-training gates + ledger row.
