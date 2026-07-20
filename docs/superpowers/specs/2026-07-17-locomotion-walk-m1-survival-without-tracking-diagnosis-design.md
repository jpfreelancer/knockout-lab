# Locomotion Walk M1 — survival-without-tracking diagnosis & re-run (design)

**Date:** 2026-07-17
**Status:** Design (for review)
**Owner:** ML / training
**Phase:** PRD Phase 3 (Walk) / pipeline Stage C — M1 re-attempt
**Builds on:** `walk_short_probe_walk_ff_start_180_A237_M_v1` (**FAIL — survival without tracking**;
`docs/run-ledger.md` row + Decisions). Post-run analysis 2026-07-17.
**Parent design:** `docs/superpowers/specs/2026-07-16-locomotion-walk-run-training-design.md` (M1 scope,
BeyondMimic-verbatim discipline, gate ladder). This spec does **not** reopen those decisions — it
sequences the next M1 attempt after the first one failed in a diagnosable mode.

---

## The one question this settles

M1 run 1 produced a policy that **survives upright but does not track the walk gait**: deterministic
`eval/gt_error/mean` **2.454 m** (threshold 0.45), `relative_body_pos/mean` **0.674**, flat across all
10 in-run eval points with **no tracking cliff** — while the optimizer stayed perfectly healthy
(EV 0.968, KL ≈0.003, σ-drift 0.00064) and `info/episode_length` rose 22→63. This is the textbook
**"survival without tracking"** degenerate optimum.

> Is the walk-tracking basin **un-reached** (too few samples on a much harder recipe than the
> idle-calibrated short-probe budget allowed — H1, budget/optimizer layer), **un-reachable** (the
> clip cannot be dynamically followed by `soma23`, or its reference-contact labels are corrupt —
> H2, clip/data layer), or **suppressed** (heavy DR/push + along-clip RSI inflate the return of a
> stiff upright brace over a not-yet-formed gait, early in training — H3, init/perturbation layer)?

The decision — spend a large budget on the verbatim recipe vs. first prove the clip is followable vs.
deviate from the recipe with a DR curriculum — rests on which hypothesis the evidence supports.
**One cheap no-train diagnostic answers the un-reached vs. un-reachable fork before any long run.**

---

## Grounding (established; do not re-litigate)

All from artifacts read directly in the 2026-07-17 post-run analysis
(`runs/eval/walk_short_probe_walk_ff_start_180_A237_M_v1/*.json`,
`runs/walk_short_probe_walk_ff_start_180_A237_M_v1/resolved_configs.yaml`,
`third_party/ProtoMotions/examples/experiments/mimic/mlp_bm_l2c2.py`).

- **The exploitable optimum is real and matches the failure signature.** The **only** termination is
  `fall = anchor_height_error > 0.25 m` — there is **no** tracking-error termination (unlike Stand's
  plain-Mimic recipe). The reward mixes a **sharp** gait term (`relative_body_pos` w1.0/σ0.3) with
  **very forgiving** velocity terms (`body_lin_vel` w1.0/**σ1.0**, `body_ang_vel` w1.0/**σ3.14**) and
  a fully-satisfiable `global_anchor_ori` (w0.5/σ0.4). The highest-return behavior that requires **no**
  tracking is: stand upright at reference anchor height (→ never terminate → farm the full
  `max_episode_length=1000`), collecting ~full `anchor_ori`, ~0.6 of `body_lin_vel` (σ1.0 vs a ~1 m/s
  walk), ~1.0 of `body_ang_vel` (σ3.14), and forgoing the sharp `relative_body_pos` (~0.08 at the
  observed 0.67 error). **Return ∝ episode length**, so the trivial upright pose out-returns a
  partially-learned gait. Observed: `anchor_ori/mean` 0.0049 (nailed), `anchor_height_error/failure_rate`
  0.0 (never falls), `relative_body_pos` 0.674 (gait not tracked), `gt_error` drifts 0.053→5.62
  (policy does not translate forward), `success_rate` flips to 1.0 = the **anchor-height gate, not
  pose**. Reward-share `env/scaled_r/relative_body_pos_mean` flat 0.48→0.46.

- **The budget was calibrated to idle-stand, not walk.** `resolved_configs.yaml`:
  `num_envs=1024`, `num_steps=32`, `training_max_steps=16,384,000` → 500 epochs × 1024 × 32 =
  **16.38M env steps**; `num_mini_epochs=2`, `batch_size=16384` → ~4 gradient steps/epoch ≈ **2,000
  total updates** for a 6×1024 actor under full DR. Idle-stand (plain Mimic) solved in ~16M because a
  hard `tracking_error` termination **forced** the cliff at epoch 150–250. BeyondMimic's soft
  anchor-height termination removes that forcing, so the crossover from upright-survival to gait must
  be reached by **sample volume alone** — and BeyondMimic is a materially harder optimization
  (6×1024 net, L2C2, learnable std, friction/COM/action/obs DR **and push**, RSI along the clip via
  `init_start_prob=0.2`).

- **Ruled out (do not re-investigate):** critic/value collapse (EV **0.968**); σ-creep (`actor/std_mean`
  drift **0.00064**, gate PASS); optimizer blow-up (`actor/approx_kl` ≈**0.003**); reward-coef drift
  (BeyondMimic recipe verbatim, no overrides — confirmed in `resolved_configs`); launcher/config wiring
  (config-wired assert passed; motion digest matches `motion.sha256`; `gate_version=locomotion_readiness_v1`,
  `admission_passed=true`); rig/env obs boundary (obs-faithfulness suite + BeyondMimic-on-`soma23`
  wiring test both green pre-run — a regression of the Stand boundary).

- **Not comparable to Stand (metric-definition change).** Termination redefined
  (`tracking_error` → `anchor_height_error`) and recipe swapped (plain Mimic → BeyondMimic). Stand's
  termination/EV numbers and its ~200-epoch cliff are **not** numerically transferable
  (`post-run-analysis`; parent spec §9). This is **run 1** of locomotion — there is **no** ≥3-run flat
  slope, so this is **not** a macro "wrong-approach" verdict. It is an expected first-integration failure.

- **The recipe is the proven, high-leverage reference.** BeyondMimic `mlp_bm_l2c2` is the sanctioned
  pure-PPO locomotion tracking baseline (CLAUDE.md). Its objective is **not** broken — it solves walk
  tracking when trained to budget. The failure is at the "did we run it enough / is the clip
  followable" level, not the reward layer.

---

## Hypotheses (mapped to leverage layer)

| ID | Hypothesis | Layer (leverage) | Consequence if true |
|---|---|---|---|
| **H1** | Basin **un-reached** — 16.4M steps (idle-calibrated short-probe budget) is 1–2 orders below what BeyondMimic needs to climb the sharp `relative_body_pos` gradient past the trivial upright optimum. | **Budget / optimizer** | Re-run at a proper budget (single variable) produces a Stand-like cliff. Cheapest fix on a proven recipe. |
| **H2** | Basin **un-reachable** — `soma23` cannot dynamically follow this clip within torque/limits, or the `ref_contact_smooth_window=7` labels are corrupt (poison training even though contacts are unobserved). | **Clip / data** | No budget lowers the floor. Fix conversion / pick another walk clip. The imitation "clip unreachable" mode. |
| **H3** | Basin **suppressed** — heavy push/DR + along-clip RSI early in training make a stiff upright brace out-return a not-yet-formed gait; the gait basin never gets to form. | **Init / perturbation distribution** | A DR/push warm-up curriculum (recipe **deviation** — must be surfaced) lets the gait basin form, then ramps robustness back. |

H1 is favored by the data (healthy optimizer + flat-not-collapsing metric + proven recipe + a demonstrably
undersized budget). H2 is the necessary de-risk before spending large compute. H3 is the exploratory pivot.

---

## Plan of attack (sequenced — cheapest rung first)

Three proposals, confidence-ranked per the post-run-analysis output; executed in a de-risking order.

### D1 — Clip dynamic-reachability + reference-contact validity *(no-train diagnostic; MEDIUM proposal, run FIRST)*

Answers the un-reached vs. un-reachable fork **before** any long run. All on the real backend (Genesis).

- **Reachability replay:** open-loop PD-follow the walk reference on Genesis — feed the clip's per-frame
  DOF targets through the **same** `make_bm_pd_action_config(robot_cfg)` used in training (no policy),
  and measure achievable `gt_error`/`relative_body_pos` and whether the anchor stays within the 0.25 m
  height band over the 167-frame clip. Reuse the zero/scripted-action Genesis stepping pattern from the
  roll-asymmetry E1 probe (`tools/eval/investigate_margin_asymmetry.py` → checkpoint-agnostic,
  reference-target-driven variant); reuse `knockout.eval.margin_eval` env construction.
  - **Read:** achievable floor ≪0.45 and stays upright → clip is **followable** → H2 weakened, commit to
    R1 (budget). Achievable floor already ≈0.67 / topples → **H2 confirmed**; no budget helps — fix the
    clip, do not fire R1.
- **Reference-contact check:** read `ref_contact` from the MotionLib
  (`runs/walk_probe/walk_ff_start_180_A237_M/walk_motion.pt`) and assert present, finite, plausible
  (feet alternate, non-empty stance), and consumable at `ref_contact_smooth_window=7`. Extends plan
  Task 6.3's presence check to **label plausibility** (parent spec §3: bad contacts poison training).
- **Anchor-band sanity (correctness, not a lever):** confirm the inherited `anchor_height_error`
  threshold 0.25 m is meaningful against `soma23`'s torso-anchor height — i.e. that the termination is a
  real fall backstop and not trivially loose for this rig. Record; do not tune the recipe value.
- **Cost:** minutes–single-env; **no training compute.** Artifacts under
  `runs/eval/walk_m1_reachability_diagnostic_2026-07-17/`.

### R1 — Budget re-run, recipe verbatim *(HIGH proposal — the primary lever; fire only if D1 clears the clip)*

- **One attributable variable:** the training budget (`training_max_steps` via a raised epoch count).
  **Everything else held verbatim** — recipe, clip, DR, push, RSI, L2C2, net, LR, `init_start_prob`.
- **Mechanism (names the exploitable-optimum element it changes):** the upright optimum out-returns the
  gait optimum only until enough gradient steps have climbed the sharp `relative_body_pos` (σ0.3) term
  to flip which basin has higher return. More budget = more updates on that term = the mechanism to move
  the policy out of the survival optimum into the tracking optimum. The healthy optimizer proves the
  headroom exists; the flat-not-collapsing metric proves the policy is pre-breakthrough, not diverged.
- **Budget target:** 1–2 orders above the idle-calibrated 16.4M. **Recommended floor ≈ 5,000 epochs
  (~164M env steps, ~12 h at the observed ~70 min/500 epochs)**; operator may stage (e.g. 2,500 →
  extend) but the tripwire below governs the stop/switch. This is a **full training run, not a short
  probe** — it must **not** raise the shared `SHORT_PROBE_EPOCHS` (single-source-of-truth for Stand);
  the budget enters via a full-run epoch/`--max-epochs` launcher parameter that **lands in
  `resolved_configs.pt`** (config-wired; resume ignores `--overrides`).
- **Compute:** ~12 h wall-clock makes R1 (and every M2 run) a **cloud-GPU** job — see
  §"Cloud-GPU execution" below. This is the priced answer to parent spec §8 **B4**.
- **Run name:** `walk_ff_start_180_A237_M_v2` (drops `short_probe`; the defining change is replacing the
  short-probe budget with a full-run budget — named by function).

### R2 — DR/push warm-up curriculum *(LOW / exploratory — recipe deviation; only if R1 plateaus)*

- **Bet:** anneal domain-randomization + push from off → full over early training so the gait basin forms
  under low perturbation before robustness is ramped back in.
- **Mechanism (init/perturbation-distribution element):** reduces the early perturbation pressure that
  makes the stiff-upright brace out-return a delicate, not-yet-formed gait (H3).
- **DEVIATION — must be surfaced for approval, not done silently** (CLAUDE.md execution contract: the
  recipe is used verbatim; the margin harness *measures* the recovery DR trains, so weakening DR trades
  against the margin gate). Genuinely higher-variance; the MACRO pivot if D1 clears the clip **and** R1
  still plateaus flat.

---

## Cloud-GPU execution (R1/R2 compute; the priced answer to parent §8 B4)

A ~12 h R1 run, plus several M2 runs, exceeds the local WSL2 box's practical duty cycle → run on a
rented single GPU. This section prices the options so the parent spec's **B4** ("cloud-GPU budget +
trigger", open) becomes a decision, not a blocker.

**Workload footprint (drives right-sizing):**
- **Single GPU.** Genesis (`genesis-world==1.0.0`) GPU sim + PPO, 1024 envs, 66-DOF humanoid.
  Compute-bound, **not** memory-bound: 1024 envs + a 6×1024 actor / 4×1024 critic fit comfortably in
  **≤24 GB** (confirm empirically on first launch). ⇒ an **RTX 4090 (24 GB) or L40S (48 GB) is the
  price/perf sweet spot; an A100 80 GB is over-provisioned on VRAM** — justified only if it finishes
  materially faster (higher throughput can make a pricier card cheaper *per run*; benchmark once).
- **Checkpoints are small & resumable:** `last.ckpt` ≈143 MB, `score_based.ckpt` ≈143 MB, TB + motion
  `.pt` small (<5 GB total). The run already checkpoints, so **interruptible/spot tiers are viable** if
  checkpoints are pushed to durable storage (ephemeral disk is wiped on termination).
- **Native-Linux cloud removes two local gotchas:** the WSL2 `libcuda.so`/`LD_LIBRARY_PATH` hack is
  unneeded; Genesis's OSMesa offscreen-render failure is WSL2-specific — but keep rendering the
  **visual gate via the MuJoCo oracle** (run post-hoc, can be local) regardless.

**Provider cost comparison** — single-GPU, on-demand/community (interruptible where noted), **as of
2026-07; GPU pricing fluctuates, verify live in-console before provisioning**. "12 h run" = $/hr × 12 h
(the R1 planning figure; actual hours are GPU-dependent — a faster card may finish sooner):

| Provider / tier | GPU (VRAM) | $/hr | 12 h run | Billing | Storage model | Reliability | Notes |
|---|---|---|---|---|---|---|---|
| **Vast.ai** (marketplace) | RTX 4090 (24 GB) | ~$0.27–0.37 | **~$3–4** | per-second | rent volume / push out | Low–Med (P2P) | Cheapest absolute; needs checkpoint+resume wired |
| **Vast.ai** | A100 PCIe (80 GB) | ~$0.67 median (0.11–1.53) | ~$8 | per-second | rent volume / push out | Low–Med | Variable hosts; batch-tolerant only |
| **RunPod** Community | RTX 4090 (24 GB) | ~$0.34–0.69 | **~$4–8** | per-second | network volume | Med | Docker-native; sweet-spot pick |
| **RunPod** Community | L40S (48 GB) | ~$0.79–0.86 | ~$9–10 | per-second | network volume | Med | Comfortable VRAM headroom |
| **RunPod** Community | A100 (80 GB) | ~$0.89–1.19 | ~$11–14 | per-second | network volume | Med | Over-provisioned VRAM |
| **RunPod** Secure | A100 (80 GB) | ~$1.39–1.49 | ~$17–18 | per-second | network volume | High | SLA-backed, non-interruptible |
| **Lambda Labs** | A100 (40 GB SXM) | ~$1.29 | ~$15 | per-minute | persistent FS | High | Fixed rate; **no spot; frequent single-GPU sellouts** |
| **HF Jobs** | L4 (24 GB) | $0.80 | ~$10 | per-minute | 400 GB **ephemeral** | Med–High | Slow card; cheap; checkpoint→Hub |
| **HF Jobs** | L40S (48 GB) | $1.80 | ~$22 | per-minute | 380 GB **ephemeral** | Med–High | Least infra to manage; matches repo's prior note |
| **HF Jobs** | A100 (80 GB) | $2.50 | ~$30 | per-minute | 1000 GB **ephemeral** | Med–High | The parent §8 "priced candidate"; ephemeral ⇒ checkpoint→Hub |
| **AWS/GCP/Azure** on-demand | A100/H100 (single) | ~$3.67–4.50+ | ~$44–54+ | per-second/hour | persistent (EBS/PD) | High | 5–10× the market; **avoid unless existing credits** |

**Reframed cost reality:** at market rates a single 12 h R1 run is **~$4–15** (RTX 4090 / L40S on
RunPod Community or Vast). Even a conservative full campaign — R1 + a possible R2 + ~4–6 M2 clip runs,
say 8 runs × 12 h — is **~$50–150** on the sweet-spot cards, **~$150–250** on managed A100. **The
binding constraint is operator setup + reliability, not dollars** — which flips B4 from a budget
question into an infra-setup task.

**Recommendation (confidence-ranked):**
- **① Primary — RunPod Community, RTX 4090 or L40S, on-demand.** Best balance: per-second billing,
  Docker-native (clean path to containerize Genesis 1.0.0 + torch 2.5.0 + CUDA), persistent **network
  volume** for `runs/`, no commitment, ~$4–10 per 12 h run. Start here for R1.
- **② Cost-floor — Vast.ai, RTX 4090/A100, interruptible.** ~$3–8 per run; adopt for the many M2 runs
  **once** checkpoint→durable-storage + auto-resume is wired and containerization is proven. Marketplace
  reliability requires the resume path to be solid first.
- **③ Simplest / least infra — HF Jobs, L40S (or A100).** Per-minute, submit a Docker image / `uv`
  script, **ephemeral storage ⇒ checkpoint-to-Hub during training** (the parent §8 mechanism). Pricier
  (~$22–30/run) but least ops overhead; matches the repo's prior candidate. Good if containerization on
  RunPod/Vast proves fiddly.
- **Avoid** hyperscaler on-demand (5–10× cost) absent existing credits.

**Local ↔ cloud division of labor (RTX 4060 Ti stays useful):** the local box **is** the machine that
produced the ~70 min/500-epoch figure, so it can run R1 itself (~12 h) — cloud is for *not monopolizing
the box* and for M2 *parallelism*, not for capability. Maximize utilization by keeping the local card on
everything that is short / single-env / eval-shaped while cloud (or an overnight local run) does the long
train:

- **Local (RTX 4060 Ti) — free, do these here:** D1 diagnostics (single-env, minutes — run before any
  cloud spend); all pre-training gates (config-wired, obs-faithfulness, BM-wiring, clip-admission);
  **post-training eval on cloud checkpoints** (pull the ~143 MB `last.ckpt`, run `eval_checkpoint` /
  `check_training_quality` / `eval_margin` / MuJoCo visual — all short); the **motion pipeline / M2 clip
  curation** (convert → correct/admit → reachability-check the next clips *while* cloud trains the
  current one); a **pre-launch smoke test** (few epochs → confirm the raised budget lands in
  `resolved_configs.pt` and the run starts cleanly — free go/no-go before paying); **Docker-image
  build/test with GPU passthrough** (prove the container locally so the cloud run works first try);
  `pytest tests/eval tests/train`.
- **Local training options (free):** run R1 **overnight** on the 4060 Ti for the single M1 re-run; or a
  **partial-budget cliff-onset check** (~1,500–2,000 epochs, ~3–5 h) to see whether `eval/gt_error/mean`
  has *started* bending before committing a full 12 h budget anywhere.
- **Cloud — where it earns its keep:** the full-budget R1 without tying up the box, and especially **M2**
  (4–6 clips training *simultaneously*) — parallelism a single local card cannot provide.
- **Card notes:** compute-bound, not memory-bound; 16 GB variant runs 1024 envs comfortably, 8 GB
  variant → drop `--num-envs` for local smoke/diagnostics. The ~288 GB/s memory bandwidth caps Genesis
  sim throughput (~2–3× slower than a 4090) — not closable by tuning; the sim step, not the tiny PPO
  nets, is the limiter.

**Operational requirements (carry into the plan, not decided here):**
- **Containerize** the stack (Genesis + torch + CUDA + this repo) into one image; RunPod/Vast are
  Docker-native, HF Jobs takes an image / `uv` script.
- **Durable checkpoints:** periodically sync `runs/<name>/` (esp. `last.ckpt`, `resolved_configs.pt`,
  TB) to a network volume (RunPod/Vast) or the Hub/S3 (HF Jobs). **Ephemeral disk is wiped on
  termination** — mandatory for spot/community/interruptible.
- **Resume-ignores-`--overrides` gotcha:** the full budget must be baked into `resolved_configs.pt`
  *before* launch; on a spot-interruption resume, confirm the resumed config still carries the full
  budget (else it silently caps at the short-probe value).
- **Backend assertion holds on cloud:** every gate still asserts the **Genesis** backend on the rented
  instance (`training-execution-protocols.mdc` §1) — cloud does not relax the real-backend rule.

## Decision rule & pre-committed tripwire

| Evidence | Verdict | Action |
|---|---|---|
| D1 reachability floor ≈0.67 / topples, or contacts corrupt | **H2 — clip un-reachable** | Do **not** fire R1. Fix conversion / re-curate a followable walk clip; re-admit; restart M1. |
| D1 clears the clip → R1 shows a `gt_error` **cliff** to <0.45 + visual walk, no skate | **H1 — budget** | **M1 scoped exit claimed.** Ledger row; proceed to M2 (parent spec §6). |
| D1 clears the clip → R1 `gt_error` stays **flat** (no cliff) through the recommended budget | **budget exonerated** | **STOP — no "one more run" at the same scale.** Escalate: re-examine clip reachability under load, then fire R2 (surface the DR-curriculum deviation for approval). |

**Tripwire (pre-committed):** exactly **one** properly-budgeted R1 run. If the primary metric
(`eval/gt_error/mean`) shows no downward cliff by the recommended budget, the verdict is *not budget* —
switch layer (R2 / clip), do not re-buy more of the same run.

---

## Success criteria (what M1 pass means; unchanged from parent §6)

- **Deployable tracking:** deterministic `eval/gt_error/mean` **< 0.45** (`locomotion_readiness_v1`).
- **Visual gate (mandatory):** natural walk gait, **no foot-skate**, upright, tracks the reference.
- **Gait margin:** a measured recovery band (existing `reference_body` orientation-kick harness).

**False-green guard (non-negotiable):** `eval/success_rate` is the **anchor-height** gate and was
already 1.0 *without any tracking* in run 1 — it is **not** a pass signal. `info/episode_length` rising
is **not** progress. Gate on **`gt_error` + visual only**. A green tracking metric with a skating or
in-place video fails the run.

---

## Gates (per `training-execution-protocols.mdc`; all on Genesis, assert backend)

- **Pre-run (R1):** config-wired (raised budget present in `resolved_configs.pt`; recipe = BeyondMimic /
  L2C2 enabled; motion digest matches `motion.sha256`); obs-faithfulness regression (rig boundary);
  BeyondMimic-on-`soma23` wiring (already green — regression). **D1 is itself the added pre-run gate**
  for this attempt (clip reachability + contacts).
- **Post-run (R1):** deterministic eval (deployable policy) → `deterministic_eval.json`; advisory
  training-quality (EV / σ-drift / tracking) → `training_quality.json`; recovery-margin
  (`reference_body`) → `margin/margin_report.json`; **human visual gate** → `visual/`.

---

## Out of scope (explicitly)

- **Any reward coef / shape change** — CLAUDE.md hard block; the recipe is the proven reference and the
  failure is not a reward-layer fault. No `alive`/uprightness/`lin_vel_z`/gait-shaping term, no
  σ/weight edits to the mimic tracking set.
- **`reset_noise` widen** — that is the *margin-band* lever (parent §6), not a fix for a baseline
  tracking failure.
- **Optimizer/critic tuning** — EV/KL/σ are all healthy; nothing to fix.
- **The deferred phase-sampled gait-margin harness** (parent §5) — M1 continues to use the existing
  orientation-kick harness.
- **Edits under `third_party/ProtoMotions/`** — recipe stays pristine; R2's curriculum, if approved,
  is wired via the composition/config layer, not a vendor edit.

---

## Artifacts & records

| Path | Contents |
|---|---|
| `runs/eval/walk_m1_reachability_diagnostic_2026-07-17/` | D1 PD-follow reachability floor + ref-contact/anchor-band report (no-train) |
| `runs/walk_ff_start_180_A237_M_v2/` | R1 checkpoint, `resolved_configs.pt`, TB (if fired) |
| `runs/eval/walk_ff_start_180_A237_M_v2/` | R1 `deterministic_eval.json`, `training_quality.json`, `margin/`, `visual/` (if fired) |

- **D1 is not a ledger row** (`docs/run-ledger.md` is training runs only) — findings write back into this
  spec. **R1 (if fired) gets one ledger row + Decisions** citing Genesis evidence.
- If the outcome yields a generic, reusable lesson (e.g. "a soft survival-only termination + forgiving
  velocity σ farms episode length; a probe budget calibrated to a trivial skill will not escape the
  survival optimum on a harder recipe — size budget to the skill, gate on tracking not survival"), add it
  to `docs/lessons-learned.md` (project-agnostic, no run IDs/paths/tuned values).

---

## Next step after approval

Invoke **writing-plans** → `docs/superpowers/plans/2026-07-17-locomotion-walk-m1-rerun.md`:
D1 reachability + contact diagnostic (no-train, can run local) → decision-rule fork → **cloud-GPU
setup** (containerize the stack; provision the §"Cloud-GPU execution" ① pick; wire durable
checkpoint sync + resume) → R1 full-budget re-run (single-variable, config-wired, Genesis backend
asserted on the rented instance) → post-training gates + ledger row → (R2 only if the tripwire fires
and the DR-curriculum deviation is approved).

---

## D1 Results (2026-07-19)

- **Artifact:** `runs/eval/walk_m1_reachability_diagnostic_2026-07-17/reachability_report.json`
- **Backend:** Genesis (asserted)
- **Contacts:** present ✓ / nonempty stance ✓ / feet alternate (8 switches) ✓
- **Anchor-band sanity:** mean ref `Chest` z = **1.17 m**; inherited fall threshold **0.25 m** (not tuned); `anchor_band_meaningful=true`
- **`mean_relative_body_pos`:** **0.428** (threshold 0.45 — **passes** the sharp BeyondMimic gait metric; trained policy on run 1 was **0.67**)
- **`mean_gt_error`:** **198 m** (global mean body-pos error — **not diagnostic** for open-loop PD follow; uncorrected first run was 120 m from missing terrain offset; even terrain-corrected ref still accumulates global XY drift under open-loop joint tracking)
- **`max_anchor_height_error`:** **0.333 m** (> 0.25 m fall band → `fell=true`)
- **Verdict (tool):** **unreachable** — anchor-height breach only; relative gait metric clears
- **H2 (clip un-reachable):** **weakened** — contacts valid; relative pose floor **below** 0.45 (not ≈0.67)
- **H1 (budget un-reached):** **still viable** — open-loop PD achieves better relative tracking than the failed trained policy; anchor breach may be an open-loop artifact, not clip corruption
- **R1 authorization (strict decision rule):** **no** — `fell=true` on anchor height. Operator may override if anchor breach is judged open-loop-only (relative pose clears).
