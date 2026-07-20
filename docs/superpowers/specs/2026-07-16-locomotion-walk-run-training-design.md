# Locomotion (Walk → Run) Training — Design

**Date:** 2026-07-16
**Status:** Design (for review)
**Owner:** ML / training
**Phase:** PRD Phase 3 (Walk) / pipeline `2026-07-09-soma-stack-training-pipeline-design.md` Stage C (locomotion)
**Predecessor:** Phase 2 (Stand) closed scoped — `docs/run-ledger.md`, run `stand_short_probe_idle_hands_on_back_rsi_v2`.

---

## 1. Purpose & scope

Train a `soma23` policy that tracks locomotion reference motion on Genesis — first a single walk
clip, then a velocity/heading-conditioned repertoire (walk + run + turn) — using imitation only, no
hand-built gait reward.

**In scope:** locomotion (walk → run) as a continuation of Stage C, reusing the Stand machinery.

**Out of scope (separate spec cycle):** Combat (Stages D/E — ASE latent space + MaskedMimic
composition). A blocker-triage roadmap for it is §8, not a design.

**Balance scope (decided):** balance is treated as **perturbed-init recovery margin on a moving
gait**, measured — never rewarded (no `alive`/uprightness/`lin_vel_z` term; `CLAUDE.md`
non-negotiables). **Ground get-up (prone → stand) is explicitly out of locomotion scope** — it is a
distinct motor skill needing get-up clips, and the pipeline steers away from sustained ground work
for a stand-up fighter (pipeline §4.1 anti-criteria). Knockdown/get-up, if ever needed, belongs to
Combat (hit-reaction → recover).

---

## 2. Decisions locked in brainstorming

| # | Decision | Rationale |
|---|---|---|
| D1 | **Locomotion first; combat is a separate spec** | Combat (Stage D/E) is blocked on locomotion landing + §4.1 clip supply + §5 admission recalibration + cloud-GPU. Designing it now would stack on three unresolved deps. |
| D2 | **Balance = perturbed-init recovery margin only; no ground get-up** | Imitation objective — balance emerges from tracking; margin is the *measure*. Get-up is a separate skill. |
| D3 | **Single walk clip probe first, then broaden single-variable** | The methodology that made Stand legible; isolates locomotion's new failure class (dynamic contact/gait); cheapest-rung failure elimination. |
| D4 | **Recipe = BeyondMimic (`mlp_bm_l2c2.py`), verbatim** | Heading-invariance is a *correctness* property for a yawing walker; the sanctioned locomotion reference (`CLAUDE.md`). Used whole, no coef/shape edits. |
| D5 | **Proceed on advisory clip-admission (like Stand) + MuJoCo visual oracle** | Buggy physics checks were retired from admission (pipeline §10); tracking-quality + visual gates are the real proof. Full §5 recalibration stays a combat-supply workstream. |
| D6 | **Exit is staged: M1 (scoped single-clip) → M2 (velocity/heading conditioning) = Phase 3** | PRD Phase 3 deliverable is velocity-conditioned; that only exists once the repertoire is broadened. |

---

## 3. The BeyondMimic recipe — what we inherit (verbatim)

Read from `third_party/ProtoMotions/examples/experiments/mimic/mlp_bm_l2c2.py`. It is **pure PPO,
no discriminator** (`PPOAgentConfig`), and it is materially different from the plain Mimic recipe
Stand used (`mlp.py`). Taking it verbatim means we inherit all of the following — none of which are
levers we may touch:

- **Heading-invariant relative-body tracking** + global anchor (torso) orientation tracking, with
  `realign_motion_with_humanoid_on_each_step=False`. This is why it fits a character that yaws
  while walking.
- **Reward set** (σ-based, region-weighted): `global_anchor_ori` (w0.5/σ0.4), `relative_body_pos`
  (w1.0/σ0.3), `relative_body_ori` (w1.0/σ0.4), `body_lin_vel` (w1.0/σ1.0), `body_ang_vel`
  (w1.0/σ3.14), `action_rate` (−0.1), soft DOF-limit penalty (−10.0). **Inherited constants — not
  tuned here.**
- **Termination:** `fall = anchor_height_error > 0.25 m` — **not** Stand's `tracking_error`
  termination. A metric-definition change; Stand's termination numbers are **not comparable**
  (`post-run-analysis`).
- **Reset noise / RSI built in:** `dof_pos_noise=0.1`, `root_rot_noise=[0.1,0.1,0.2]` (the exact
  value Stand's `rsi_v1` hand-added), plus root pos/vel/ang-vel noise. **Perturbed init is already
  the training distribution.**
- **Domain randomization built in:** action noise, friction (0.3–1.6 static), COM offset, obs
  noise, **and push perturbation** (`PushDomainRandomizationConfig`, interval 1–3 s, up to
  0.5 m/s linear / ~0.5 rad/s angular). **Recovery-from-perturbation is trained by construction.**
- **L2C2 regularization** (noisy↔clean obs MSE), **learnable std** (init −2.9), Adam actor 2e-5 /
  critic 1e-4, 6×1024 actor trunk, 4×1024 critic.
- **Reference contacts consumed:** `ref_contact_smooth_window=7` (even though live contacts are not
  observed: `observe_contacts=False`). ⇒ bad walk-clip contact labels can still poison training
  → §6 pre-run check.

**Consequence for the plan:** because RSI + push + DR ship inside the recipe, there is **no
separate "add RSI" run** (the Stand `rsi_v1/v2` pattern). The margin harness (§5) *measures* the
recovery the recipe already trains. The only sanctioned knob if a margin band fails is a
single-variable `reset_noise` widen (an **init-distribution** change, not a reward coef — the same
class of change Stand made), starting from the recipe baseline.

---

## 4. Architecture — reuse vs new

Single-source-of-truth composition (`clean-code.mdc`): the experiment file *selects* the recipe and
a gate profile; it never restates reward or rig truth.

| Piece | Stand (today) | Locomotion (this spec) |
|---|---|---|
| Experiment composition | `configs/experiment/mimic_stand.py` (imports plain `mlp.py`) | **new** `configs/experiment/mimic_walk.py` — imports `agent_config`, `env_config`, `configure_robot_and_simulator`, `apply_inference_overrides`, `motion_lib_config`, `scene_lib_config` from **`mlp_bm_l2c2`** (same symbol set; confirmed exported). Local `terrain_config` only if the Genesis `.sum()` proportions shim is still needed. |
| Margin-widen variant | `mimic_stand_rsi*.py` | **new** `mimic_walk_rsi.py` — *only if* a margin band fails; single-variable `reset_noise` widen from the recipe baseline. |
| Launcher | `tools/train/launch_stand_short_probe.py` | generalize it (or add `launch_walk_short_probe.py`) — same config-wired assert: overrides landed in `resolved_configs.pt` (resume ignores `--overrides`). |
| Gate profile | `stand_readiness_v1` (`knockout/eval/gate_profiles.py`) | **new** `locomotion_readiness_v1` — selects **thresholds only**. `gt_error` bar derived from the rig's characteristic length-scale / the reference recipe, **not** hand-picked as a lever. |
| Post-training quality gate | `tools/eval/eval_checkpoint.py`, `tools/eval/check_training_quality.py` | **reused as-is** (`eval/gt_error/mean`, `success_rate`, EV, σ-drift). |
| Margin eval | `tools/eval/eval_margin.py` (static-pose kicks, `reference_body` frame) | **extended to gait** (§5) — the one genuinely new build. |
| Motion supply | single idle `.pt` (`tools/motion/`) | new walk `.pt` via `convert_soma23_*_to_proto.py`; single clip first. |

Backend unchanged: Genesis, `soma23` sim params `fps=60, decimation=2, substeps=2`
(120 Hz physics / 60 Hz control) — **not** IsaacLab's 120/4 numbers (`deep-dive-soma23.md` §6).

---

## 5. Gait margin harness (the one new build)

Stand's harness kicks a **static** reference pose; a walking character has **gait phase**, so a
fixed-magnitude perturbation lands differently at toe-off vs mid-stance. Extension:

- **Phase-sampled perturbation:** apply geodesic-fair kicks at a representative *set* of gait phases
  (not one static pose); report the per-phase and worst-phase result.
- **Vocabulary:** keep the ±roll / ±pitch kicks; **add a fore-aft shove** (gait-relevant
  longitudinal push). Note the recipe's own push-DR is 3-axis and randomly timed — the harness
  differs in that it is a *deterministic, graded* probe for a margin number.
- **Metric = re-convergence to reference tracking** after the perturbation (does the gait recover to
  low `gt_error`), not a static hold. Margin = the largest perturbation from which the gait
  re-converges.
- **Frame:** keep the `reference_body` / heading-relative framing established by the
  roll-asymmetry investigation (`2026-07-12-margin-roll-asymmetry-investigation.md`,
  `2026-07-13-reference-centered-margin-eval-design.md`) so we do not reintroduce a world-frame
  eval artifact. Reuse `eval_margin.py`'s geodesic-fair kick machinery.

Deferred detail (for the plan, not decided here): exact gait-phase sample count and the
re-convergence window length.

---

## 6. Run sequence & milestones

Single-variable discipline resumes *after* the (unavoidable) phase-boundary jump on run 1.

- **M1 — single walk clip, BeyondMimic.** One clean forward-walk clip (clean start/end near neutral,
  loopable, single-actor, SOMA-native). Recipe includes RSI + push + DR by construction.
  - *This run changes both clip (idle→walk) and recipe (plain→BeyondMimic) vs the last Stand run* —
    a phase-boundary jump, **not** single-variable. Accepted because BeyondMimic is the canonical
    locomotion baseline, used verbatim, and starting from it (rather than ablating into it) is the
    correct discipline.
  - **Pass = M1 scoped exit:** deployable deterministic tracking (`eval/gt_error/mean` under
    `locomotion_readiness_v1`, `success_rate`), **visual gate** (natural walk, **no foot-skate /
    skating**), and a measured **gait margin** band.
  - If a margin band fails: single-variable `reset_noise` widen (`mimic_walk_rsi.py`), one knob,
    one ledger row — the Stand `rsi` pattern, from the recipe baseline. Do **not** touch reward.
- **M2 — broaden the MotionLib to walk + run + turn clips.** Velocity/heading conditioning emerges
  from the mimic future-reference frames (`future_steps=[1,2,4,8]`) — **no new reward**. Additive,
  single-variable (the clip set is the changed variable).
  - **Pass = Phase 3 exit:** the policy tracks *distinct* target speeds and headings, and behavior
    **differentiates** by target (a slow-walk target yields a visibly different gait than a run
    target); tracking + visual + margin hold across the set. Confirm the heading-invariant reward
    still yields correct **global path/velocity** following (see §7).

Each run ends with a `docs/run-ledger.md` row citing real-backend (Genesis) evidence.

---

## 7. Gates

**Pre-training (validate inputs before compute):**

- **Config-wired** (`launch_*` assert): the BeyondMimic recipe and motion digest landed in
  `resolved_configs.pt`.
- **Obs-faithfulness** (`suites/obs_faithfulness.py`): rig wiring unchanged from Stand — likely
  already green; re-run if the env boundary changed.
- **Advisory clip-admission + MuJoCo visual oracle** on the walk clip (D5).
- **BeyondMimic-on-`soma23` wiring check (new, correctness — not tuning):** verify the recipe's
  common-naming assumptions resolve on `soma23`: `all_left_foot_bodies` / `all_right_foot_bodies`
  contact-body groups exist; the anchor (G1 default `torso_link`) resolves to a `soma23` torso
  body; `make_bm_pd_action_config(robot_cfg)` builds; `ref_contact_smooth_window=7` reference-contact
  consumption is valid for the walk clip (the §3 contact-label risk). A mis-resolution here is a
  hard stop, not a tuning problem.

**Post-training (did it learn? does the video look right?):**

- **Deterministic eval** = the deployable policy (the gate); stochastic drives training decisions.
  Divergence (stochastic healthy, deterministic degrades) → stop (σ-creep / non-deployable).
- **Training-quality gate** (`check_training_quality.py`): tracking vs baseline, EV, σ-drift.
- **Visual gate (mandatory):** foot-contact realism (no skating) is a call charts cannot make.
- **Gait margin** (§5).

All gates **run on Genesis and assert the backend** (`training-execution-protocols.mdc` §1);
"green" = no obvious failure found, never predicted success.

---

## 8. Combat roadmap / blocker-triage (NOT a design — a dependency map)

Combat is **Stages D + E** (pipeline §7–§8): an **ASE** adversarial latent skill space over
~12–18 curated combat clips (frozen once built), then a **MaskedMimic** build/stat-conditioned
composition policy. It gets its **own spec cycle** after this locomotion phase lands. It is a
*different objective* from the mimic-tracking reference here (AMP/ASE discriminator, not pure PPO) —
do not conflate. Before that spec can start, four blockers must be triaged, in rough dependency
order:

| # | Blocker | State today | What "cleared" looks like | Owner-type |
|---|---|---|---|---|
| B1 | **Locomotion landed** | this spec | Phase 3 exit (M2) claimed in the ledger | ML (this work) |
| B2 | **Trustworthy clip-admission gate** (pipeline §5) | advisory; spike came back NO-GO (mostly "suite not calibrated") | §5.2 recalibration protocol done (heading-relative handedness; contact-label robustness; orientation-space fidelity; coarse-sphere margins) + Gate 1c (real BONES-SEED BVH) executed; promoted advisory→blocking | ML + data |
| B3 | **Combat-clip supply** (pipeline §4.1, PRD §12) | ~20 "Martial Arts" clips of 142k; more in adjacent categories (boxing under "Sport") | ~12–18 hand-curated clips meeting the §4.1 hard/coverage criteria (strikes, guard, footwork, defense, **hit-reactions**), each admitted on Genesis | product/data + license decision |
| B4 | **Cloud-GPU budget + trigger** (PRD §12, pipeline §12.1) | open; ASE on single GPU at 66 DOF may be impractical | a pre-declared budget + trigger (HF Jobs A100 ~\$2.50/hr is a priced candidate; ephemeral storage ⇒ checkpoint-to-Hub during training) | business |

Two open decisions that also gate B3/B-combat and cannot be resolved from the codebase:

- **BONES-SEED commercial-use tier** (Academic / <\$1M Qualifying Startup / paid) — a business
  decision (PRD §13.8); §6 carve-out permits RL-control-policy training regardless of tier once
  resolved.
- **Stat conditioning is first-class from the first Phase-4 run — not retrofittable** (PRD §12).
  Lock the pipeline stat dims **before** combat: footwork, balance, speed, stamina (→ game-facing
  Strength / Stamina / Agility); randomize per episode over the full range; validate behavior
  differentiates. This is a MaskedMimic (Stage E) design concern to carry into that spec.

**Sequencing recommendation:** land B1 (this spec) while B2 (admission recalibration) and B3/B4
(clip curation + cloud-GPU/license decisions) proceed in parallel as their own workstreams. The
combat spec opens only when B1–B4 are cleared; it is not started against unresolved dependencies.

---

## 9. Risks & open items

| Risk / item | Handling |
|---|---|
| **Foot-slide / skating** | A visual/contact-realism failure caught by the mandatory visual gate — never patched with a reward term. |
| **Heading-invariance masks global path error** | M2 must confirm the policy follows the *intended* global path/velocity, not just local relative pose. |
| **BeyondMimic authored for G1** | §7 wiring check: contact-body groups, torso anchor, PD action config, reference-contact consumption must resolve on `soma23` before any run. |
| **Recipe swap is a large simultaneous change** | Accepted across the phase boundary (verbatim canonical baseline); single-variable discipline resumes afterward. |
| **66-DOF + DR + push training cost** | Higher than idle; size `num_envs`/batch and budget more wall-clock; single-variable. |
| **Clip loop seam** | Prefer clean start/end near neutral; Stand logged loop-seam as non-blocking. |
| **Admission advisory** | Same accepted discipline as Stand; §5 recalibration stays the combat-supply workstream (B2). |
| **Termination redefined vs Stand** | `anchor_height_error` ≠ `tracking_error`; do not compare Stand's termination numbers (`post-run-analysis`). |

---

## 10. Summary

Locomotion continues Stage C on the **BeyondMimic recipe used verbatim** — which already brings
heading-invariant tracking, RSI, domain randomization and push perturbation, so balance-recovery is
*trained by construction* and only *measured* (via a gait-extended margin harness), never rewarded.
The path is **single walk clip (M1, scoped) → broadened walk+run+turn repertoire (M2 = Phase 3
exit)**, reusing the Stand machinery, one attributable variable per run after the phase-boundary
jump. Combat (§8) is a separate, later spec, blocked on this landing plus a trustworthy admission
gate, curated combat clips, and a cloud-GPU/license decision.
