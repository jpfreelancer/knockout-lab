# Stand short probe v3 — upright reference clip retrain

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

Date: 2026-07-13
Status: design locked (pending user review → implementation plan)
Supersedes as **active stand probe**: `stand_short_probe_idle_loop_v2` (obese_idle, ≈16.9° lean).
Does **not** invalidate v2 ledger history — v2 remains the control run on the leaned clip.

## Purpose

Re-run the plain-Mimic stand short probe on an **upright** reference clip so that:

1. The policy learns a neutral stand equilibrium (not a 17° rolled lean baked into mocap).
2. Post-training **reference-centered margin eval** measures recovery around a pose that
   matches visual "standing" — not around an off-nominal lean.
3. We can judge whether the v2 margin basin failure was **clip-induced** (leaned reference)
   vs **policy/recipe-limited** before opening a training-distribution spec.

This is a **single-variable** retrain: **motion supply only**. Everything else matches v2.

## Decisions (locked)

| Field | Value |
|---|---|
| **Run id** | `stand_short_probe_idle_hands_on_back_v1` |
| **Clip** | `idle_hands_on_back_start_001__A268_M` (mini corpus motion index 54) |
| **Motion file** | `runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt` (built 2026-07-13) |
| **Recipe** | Plain Mimic — vendored `examples/experiments/mimic/mlp.py` verbatim (no reward coef/shape changes) |
| **Backend** | Genesis (`genesis-world==1.0.0`) |
| **Gate profile** | `stand_readiness_v1` (experiment selects; thresholds not in experiment module) |
| **Epochs** | `SHORT_PROBE_EPOCHS = 500` from `configs/experiment/mimic_stand.py` |
| **Launcher overrides** | `agent.num_steps=32`, derived `agent.training_max_steps`, `agent.evaluator.eval_metrics_every=50` (same as v2) |
| **num_envs / batch** | 1024 / 16384 (launcher defaults) |
| **Resume** | **No** — new clip ⇒ train from scratch; v2 checkpoint is not warm-startable |

### Why this clip

- Frame-0 lean **3.3°** (mean 4.5°, max 5.6°) vs **16.9°** on `obese_idle_loop_max_001__A086_M`.
- Near-stationary: root xy travel **≈0.018 m** over 178 frames (true stand, not a locomotion turn).
- **Physical admission PASS** on the single-clip subset (all data-correctness checks green).
- **Stand membership PASS** (`root_travel_m≈0.018`, `planted_fraction=1.0`).
- User accepted arms-on-back as non-blocking for the stand objective.

### Known clip caveat (recorded, not blocking)

- Name is `_start`, not `_loop` — last-frame lean (5.6°) vs first (3.3°) is a small loop seam
  (~2.3°). Acceptable for this probe; note in ledger if training shows loop-boundary artifacts.

## Single-variable discipline

**Changed:** `stand_motion.pt` path passed to launcher (`--stand-motion`).

**Unchanged (must match v2):**

- `configs/experiment/mimic_stand.py` — `SHORT_PROBE_EPOCHS`, `EVAL_METRICS_EVERY`, `GATE_PROFILE`
- Robot config / MJCF / `control_info`
- PPO hyperparams from vendored `mlp.py` (no `--overrides` beyond epoch math trio)
- Genesis sim params via `configure_robot_and_simulator`
- Termination + reward layout (plain Mimic MDP)

**Explicitly out of scope (separate specs):**

- Training-distribution / perturbed-init changes (RSI widening, heading-relative inits)
- Reward coef / shape / Path B train-fallback on v2
- Metadata-driven BONES-SEED selection pipeline (parallel track)
- Phase 2 stand exit claim (margin must pass on the new checkpoint first)

## Pre-training gates (before launch)

Per `training-execution-protocols.mdc` §1. Rig/env unchanged since v2; **clip-set changed** —
re-run clip admission on the artifact actually loaded (already done at build time).

| Gate | Status / action |
|---|---|
| **Clip admission** | **DONE** — `build_probe_motion` on subset 2026-07-13; `admission_passed: true`; provenance sidecar present |
| **Stand membership** | **DONE** — independent re-confirm on subset: `is_member=True` |
| **Visual oracle (clip)** | **DONE** — user reviewed `runs/eval/idle_clip_candidates/idle_hands_on_back_start_001__A268_M/{front,side}.mp4`; upright stand accepted |
| **Obs-faithfulness** | **Re-run if stale** — rig/env unchanged; if last obs-faithfulness predates soma23 port, run `suites/obs_faithfulness.py` on Genesis before launch; hard stop on any FAIL |
| **Config-wired** | **Post-launch assert** — `resolved_configs.pt` contains `training_max_steps`, `num_steps=32`, `eval_metrics_every=50`, motion file digest matches `stand_motion.sha256` |

Launcher preflight (`load_training_motion_lib`) already enforces provenance + admission on the motion path.

## Launch command

```bash
source .venv_wsl/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH

python tools/train/launch_stand_short_probe.py \
  --stand-motion runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt \
  --experiment-name stand_short_probe_idle_hands_on_back_v1 \
  --num-envs 1024 \
  --num-steps 32 \
  --batch-size 16384
```

Post-launch: assert `runs/stand_short_probe_idle_hands_on_back_v1/resolved_configs.pt` epoch math
→ exactly 500 epochs (same assert as v2 launcher).

## Post-training gates (after run)

Execute in order; hard stop on obvious failure. Record artifacts under `runs/eval/stand_short_probe_idle_hands_on_back_v1/`.

| Step | Tool / artifact | Pass signal |
|---|---|---|
| 1. Training-quality (advisory) | `tools/eval/check_training_quality.py` | TB slope: `eval/gt_error/mean` trajectory; `critic/explained_variance` health; note EV collapse post-solve pattern from v2 |
| 2. Deterministic eval | `tools/eval/eval_checkpoint.py` | `eval/gt_error/mean` ≤ 0.45 m; `eval/success_rate` = 1.0 (deployable policy) |
| 3. Policy visual | `tools/eval/render_policy.py` | Human: upright idle; no plank topple; arms-on-back acceptable |
| 4. Margin eval | `tools/eval/eval_margin.py --render-worst` | Report-only; `kick_frame: reference_body`; clean δ=0 reproduces det-eval gt_error; read recovery basin |

**Margin read expectations (hypothesis to test, not pass/fail thresholds yet):**

- Clean `pg_horizontal_after_kick` ≈ **0.05–0.06** (upright reference), not ≈0.29.
- Recovery basin **wider and more symmetric** than v2 margin v3 read on obese_idle — especially roll ±5°.
- If margin still fails at ±5° on an upright reference → **training-distribution spec** is warranted
  (not another clip swap).

## Success criteria (this probe)

**Minimum (same bar as v2 PARTIAL PASS):**

1. Run completes 500 epochs without NaN/crash.
2. Post-hoc det eval: `eval/gt_error/mean` ≤ **0.45 m**, `eval/success_rate` = **1.0**.
3. Visual gate: upright stand (human).

**Stretch (informs Phase 2, not claimed here):**

4. Reference-centered margin: recovery at ±5° roll **and** pitch on both signs (success 1, gt near clean).
5. Margin basin materially better than v2 obese_idle v3 table (document side-by-side in ledger Decisions).

**Does NOT claim:** Phase 2 stand exit, deployable combat policy, or metadata pipeline complete.

## Ledger

- **New row** after post-training gates: `stand_short_probe_idle_hands_on_back_v1`.
- **Decisions** must state: single-variable clip swap; v2 comparison; margin read vs v2;
  whether training-distribution spec is triggered; Phase 2 still unclaimed unless margin passes.

Probe clip build is **not** a ledger row (investigation/spec artifact — recorded here and in
`runs/stand_probe/idle_hands_on_back_v1/`).

## Artifacts map

| Path | Contents |
|---|---|
| `runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt` | Single-clip MotionLib (admitted) |
| `runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt.provenance.json` | Digest-bound provenance |
| `runs/stand_probe/idle_hands_on_back_v1/admission/` | Admission run from build |
| `runs/stand_short_probe_idle_hands_on_back_v1/` | Training run (checkpoint, TB, resolved_configs) |
| `runs/eval/stand_short_probe_idle_hands_on_back_v1/` | Post-training eval artifacts |
| `runs/eval/idle_clip_candidates/idle_hands_on_back_start_001__A268_M/` | Pre-train visual review |

## Risks

| Risk | Mitigation |
|---|---|
| `_start` loop seam | Monitor in-run eval for end-of-clip spikes; note in ledger |
| Arms-on-back pose confounds margin | User waived; margin is root-orientation only (dof unchanged at kick) |
| Under-train repeat of v1 | 500 epochs + in-run eval every 50 (v2 lesson) |
| EV advisory FAIL post-solve | v2 precedent — do not block on EV alone if tracking + visual pass |
| Treating margin green as Phase 2 | Margin green = no obvious failure; Phase 2 exit is separate PRD gate |

## Next step after approval

Invoke **writing-plans** → `docs/superpowers/plans/2026-07-13-stand-short-probe-idle-hands-on-back-v1.md`
(pre-flight checklist → launch → post-training gate ladder → ledger → margin comparison read).
