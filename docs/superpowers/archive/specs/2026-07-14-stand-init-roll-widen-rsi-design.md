# Stand init-orientation RSI — roll-widen retrain (design)

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

Date: 2026-07-14
Status: design draft (pending user review → implementation plan)
Builds on: `stand_short_probe_idle_hands_on_back_rsi_v1` (orientation RSI, PARTIAL PASS).
Triggered by: that run's reference-centered margin read — orientation RSI
`root_rot_noise=[0.1,0.1,0.2]` (roll/pitch ±5.7°) **fixed exactly the ±5° band it
covers** (roll_−5 1.240→0.104 m, success 0→1; roll-sign asymmetry eliminated) but
**±10° roll still fails** (gt ≈1.09–1.15, success 0). Clean tracking preserved
(det gt 0.067 m). This is the **High-confidence Proposal 1** from the rsi_v1
post-run analysis: the recovery basin ≈ the init-distribution support, so extend
the roll init support past ±10°.

## Purpose

Extend the **root-orientation init support on the roll axis** so the policy learns
to re-sync tracking from roll displacements up to ±10° — the exact region rsi_v1
cannot recover from. This is a **single-variable** retrain vs
`stand_short_probe_idle_hands_on_back_rsi_v1`: **the roll component of
`root_rot_noise` only** (0.1 → 0.2 rad), everything else identical.

It tests one hypothesis: **is the roll recovery basin bounded by the roll init
support?** rsi_v1 already established that the basin tracks the support at ±5°;
this run asks whether that relationship extends to ±10°.

- If roll ±10° both signs recover (success 1.0, gt < 0.45) with clean tracking
  preserved → hypothesis confirmed; the roll basin is roll-init-support-bounded.
- If roll ±10° still fails despite ±11.5° roll init → the roll basin is **not**
  simply support-bounded (recipe/capacity or an intrinsic roll-vs-pitch
  asymmetry), and the next move escalates per the forward-check — not more roll RSI.

## Grounding (from `stand_short_probe_idle_hands_on_back_rsi_v1`, do not re-litigate)

- **Clean tracking is solved and deployable**: det `gt_error` 0.067 m, success 1.0,
  upright arms-on-back visual (**human visual gate PASSED 2026-07-14**). Breakthrough
  cliff epochs 150→200. EV healthy (0.84 final, no post-solve collapse). Not touched
  by this spec.
- **The ±5° fix is real and single-variable-attributed**: only `root_rot_noise` was
  added vs the no-RSI run; roll_−5 went 1.240→0.104 m. The mechanism (init support =
  recovery basin) is confirmed at ±5°.
- **The remaining failure is a recovery-desync, not a topple**: at roll_±10 the
  per-env min gt is ≈0.085 m (some envs recover) but mean ≈1.1 m with success 0, and
  post-kick `pg` is only 0.13–0.22 (body still roughly upright) — a
  basin-of-attraction failure just beyond the trained ±5.7° roll support.
- **Roll is intrinsically narrower than pitch per unit init**: at equal init support
  (±5.7° both axes), pitch recovers to ±10° while roll only reaches ±5°. This run
  widens **roll only**, leaving pitch at the reference value, to keep the read clean
  and target the narrower axis.
- **Exploitable-optimum characterization**: sole termination `tracking_error`
  (max body-pos error > 0.5 m; `mlp.py:66`, `threshold=0.5`); dense exp-MSE tracking
  reward (gt/gr/gv/gav/rh, weights 0.5/0.3/0.1/0.2/0.2); init = clip reference pose +
  `root_rot_noise`. The policy has recovery gradient only within the init support —
  this spec widens exactly that support on the roll axis, **not** a reward term.

## Decisions (locked)

| Field | Value |
|---|---|
| **Run id** | `stand_short_probe_idle_hands_on_back_rsi_v2` |
| **Change vs prior run** | `reset_noise.root_rot_noise` roll component **0.1 → 0.2 rad** → `[0.2, 0.1, 0.2]` (pitch, yaw unchanged) |
| **Clip** | `idle_hands_on_back_start_001__A268_M` — **same motion file** as rsi_v1 (`runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt`) |
| **Mechanism** | Built-in ProtoMotions RSI (`RobotNoiseConfig.root_rot_noise`, world-Euler, applied in `BaseEnv.reset`) — same as rsi_v1 |
| **Magnitude** | `root_rot_noise=[0.2, 0.1, 0.2]` rad = roll **±11.5°**, pitch ±5.7°, yaw ±11.5° (uniform); roll widened to cover ±10° with margin (0.175 rad = ±10°) |
| **Other `reset_noise` fields** | **Default 0** (`dof_pos_noise`, `root_pos_noise`, `root_vel_noise`, `root_ang_vel_noise`) — unchanged from rsi_v1 |
| **Domain randomization** | **None** (not added) |
| **Recipe** | Plain Mimic — vendored `mlp.py` reward/shape **verbatim** (no coef/shape change) |
| **Backend** | Genesis (`genesis-world==1.0.0`) |
| **Gate profile** | `stand_readiness_v1` (selected, not defined) |
| **Epochs** | `SHORT_PROBE_EPOCHS = 500` from `configs/experiment/mimic_stand.py` |
| **Launcher overrides** | `agent.num_steps=32`, derived `training_max_steps`, `eval_metrics_every=50` (same trio as prior runs) |
| **num_envs / batch** | 1024 / 16384 |
| **Resume** | **No** — new init distribution ⇒ train from scratch; new `resolved_configs.pt` bakes `reset_noise` (avoids resume-ignores-`--overrides`) |

### Deviation note (recorded, not a silent choice)

rsi_v1 deliberately matched `root_rot_noise` to the BeyondMimic reference value
`[0.1, 0.1, 0.2]`. This run widens the **roll** component past the reference to
`0.2`. That deviation is **sanctioned by the rsi_v1 spec's own forward-check**:
> "If this run confirms the mechanism but under-recovers, broadening … is a
> follow-up spec, not this one."
rsi_v1 confirmed the mechanism at ±5° and under-recovered at ±10°, so widening the
roll init support is the pre-declared follow-up. This is an **init-distribution**
change, not a reward change — the no-hand-tuning rule does not apply to `reset_noise`.

## Single-variable discipline

**Changed vs `stand_short_probe_idle_hands_on_back_rsi_v1`:** the roll component of
`reset_noise.root_rot_noise` (0.1 → 0.2 rad). Pitch (0.1) and yaw (0.2) unchanged;
all other noise fields remain 0.

**Unchanged (must match rsi_v1):**

- Clip / motion file / provenance (identical `stand_motion.pt`)
- Reward + termination layout (plain-Mimic MDP; vendored `mlp.py` verbatim)
- PPO hyperparams, epoch trio (`num_steps=32`, 500 epochs, `eval_metrics_every=50`)
- Robot config / MJCF / `control_info`; Genesis sim params
- `init_start_prob=0.2`, `resample_on_reset=True` (vendored defaults)
- pitch and yaw `root_rot_noise` components

**Explicitly out of scope (separate specs):**

- Widening pitch or yaw; fuller reference `reset_noise` block (dof/pos/vel/ang-vel)
  or domain randomization (Proposal 2 — only if this run under-recovers)
- BeyondMimic recipe swap (`mlp_bm_l2c2.py`) — Proposal 3, the recipe-layer
  escalation reserved for when the init layer is exhausted
- Second clip, reward coef/shape, Phase 2 stand-exit claim

## Mechanism (how the change is wired — no vendor edits)

The current RSI module `configs/experiment/mimic_stand_rsi.py` bakes a module-level
constant `STAND_INIT_ROOT_ROT_NOISE = [0.1, 0.1, 0.2]` into its local
`configure_robot_and_simulator`. To add a second magnitude **without mutating
rsi_v1's module** (its identity + test must stay valid for reproducibility) and
**without duplicating the wiring** (single source of truth), refactor the RSI module
to expose a parameterized factory, then add a thin roll-widen module:

| Path | Change |
|---|---|
| `configs/experiment/mimic_stand_rsi.py` **(refactor, behavior-preserving)** | Extract `make_configure_robot_and_simulator(root_rot_noise)` returning the wrapper that calls the vendored `configure_robot_and_simulator` then sets `reset_noise = RobotNoiseConfig(root_rot_noise=list(root_rot_noise))`. Keep module-level `STAND_INIT_ROOT_ROT_NOISE = [0.1, 0.1, 0.2]` and `configure_robot_and_simulator = make_configure_robot_and_simulator(STAND_INIT_ROOT_ROT_NOISE)` — **rsi_v1 behavior and its test unchanged**. |
| `configs/experiment/mimic_stand_rsi_wide.py` **(new)** | Re-export the `mimic_stand` composition (as `mimic_stand_rsi` does); define `STAND_INIT_ROOT_ROT_NOISE_WIDE = [0.2, 0.1, 0.2]`; set `configure_robot_and_simulator = make_configure_robot_and_simulator(STAND_INIT_ROOT_ROT_NOISE_WIDE)` imported from `mimic_stand_rsi`. No other logic. |
| `tests/train/` | New test for `mimic_stand_rsi_wide`: asserts it wraps the vendored recipe (contact bodies set) **and** sets `reset_noise.root_rot_noise == [0.2, 0.1, 0.2]` with all other noise fields 0/None, and re-exports the epoch math unchanged. Leave `test_mimic_stand_rsi_experiment.py` and `test_mimic_stand_experiment.py` **unchanged**. |
| `tools/train/launch_stand_short_probe.py` | **No change** — already accepts `--experiment-module`; point the run at `configs.experiment.mimic_stand_rsi_wide`. |

`reset_noise` is applied in `BaseEnv.reset` via world-Euler
`quat_mul(euler_noise, ref_rot)`, resolved into `resolved_configs.pt` by
`train_agent.py` at config time (not a CLI override).

## Held-out margin guarantee (why this is not a false green)

Same two independent reasons as rsi_v1:

1. **Frame + distribution mismatch.** Training noise is world-Euler, continuous,
   uniform on all three axes; the margin eval applies **discrete body-axis** roll/pitch
   kicks (`compose_reference_root_kick`, reference-centered) at fixed {5,10,15}°.
2. **Eval disables `reset_noise`.** The evaluator sets `reset_noise = None` (and
   `_push_enabled=False`) during `evaluate()`, so det eval and margin eval both spawn
   on the clean reference pose. The margin kick is the only perturbation.

Additional check specific to this run: because roll init now reaches ±11.5° while the
eval probes ±10°, confirm the margin eval remains a genuine test of **recovery** (the
policy still starts from the clean reference and must re-sync after the kick), not a
memorized-init artifact.

## Pre-training gates (before launch — `training-execution-protocols.mdc` §1)

Rig / env / clip unchanged from rsi_v1; only the roll `reset_noise` magnitude changes.

| Gate | Status / action |
|---|---|
| **Clip admission** | **Reuse** — identical `stand_motion.pt` + provenance sidecar already admitted (`admission_passed: true`); no rebuild |
| **Stand membership** | **Reuse** — same clip |
| **Obs-faithfulness** | Rig/env unchanged from rsi_v1; re-run only if the last obs-faithfulness predates the current soma23 port; hard stop on any FAIL |
| **Config-wired** | **Post-launch assert** on `resolved_configs.pt`: `reset_noise.root_rot_noise == [0.2, 0.1, 0.2]`; all other `reset_noise` fields 0; `num_steps=32`; `training_max_steps` → exactly 500 epochs; `eval_metrics_every=50`; motion digest matches `stand_motion.sha256` |

## Launch command

```bash
source .venv_wsl/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH

python tools/train/launch_stand_short_probe.py \
  --stand-motion runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt \
  --experiment-module configs.experiment.mimic_stand_rsi_wide \
  --experiment-name stand_short_probe_idle_hands_on_back_rsi_v2 \
  --num-envs 1024 \
  --num-steps 32 \
  --batch-size 16384
```

## Post-training gates (after run — execute in order, hard stop on obvious failure)

Record artifacts under `runs/eval/stand_short_probe_idle_hands_on_back_rsi_v2/`.

| Step | Tool / artifact | Pass signal |
|---|---|---|
| 1. Training-quality (advisory) | `tools/eval/check_training_quality.py` | `eval/gt_error/mean` slope; `critic/explained_variance` health; **watch for clean-tracking regression** (wider RSI too aggressive → rise-then-plateau) |
| 2. Deterministic eval | `tools/eval/eval_checkpoint.py` | `eval/gt_error/mean` ≤ 0.45 m; `eval/success_rate` = 1.0 |
| 3. Policy visual | `tools/eval/render_policy.py` | Human: upright idle; no plank topple; arms-on-back acceptable |
| 4. Margin eval | `tools/eval/eval_margin.py --render-worst` | `kick_frame: reference_body`; clean δ=0 reproduces det-eval; read roll ±10° recovery vs the rsi_v1 table |

## Success criteria (this probe)

**Minimum (do not regress the deployable policy):**

1. Run completes 500 epochs without NaN/crash.
2. Det eval: `eval/gt_error/mean` ≤ **0.45 m**, `eval/success_rate` = **1.0**.
3. Visual: upright stand (human).
4. Clean tracking not materially worse than rsi_v1 (`gt_error` stays ≲ ~0.12 m,
   success 1.0) — guards against wider RSI collapsing the clean optimum.
5. **±5° recovery not regressed** — roll and pitch ±5° both signs still recover
   (progress-signal check: an open failure must shrink, not rotate).

**Stretch (the point of the run):**

6. Reference-centered margin: **roll ±10° both signs recover** (success 1.0,
   `gt_error` < 0.45 m) — the primary target.
7. No new failure introduced at pitch ±5°/±10° (previously passing).

**Does NOT claim:** Phase 2 stand exit, deployable combat policy, or that this is the
final init distribution — only whether widening roll init support widens the roll
recovery basin to ±10°.

## Forward check (predict, don't react)

Pre-declared next failure modes and the pre-emption:

- **Clean tracking degrades (rise-then-plateau).** Roll ±11.5° init may be too
  aggressive for from-scratch plain-Mimic stand. Watch in-run `eval/gt_error/mean`
  slope; if it plateaus above rsi_v1's 0.067 without a clean solve, the follow-up is
  **narrower roll** (e.g. 0.175 rad), not wider.
- **Roll ±10° still fails despite ±11.5° init.** Then the roll basin is **not** simply
  support-bounded → the gap is an intrinsic roll-vs-pitch asymmetry (recipe/capacity),
  and the escalation is **Proposal 2** (fuller reference `reset_noise` block — velocity
  / dof init mass for recovery dynamics), then **Proposal 3** (BeyondMimic recipe) if
  that also plateaus. Not more roll RSI.
- **Progress-signal check:** a previously-recovering condition (roll/pitch ±5°, pitch
  ±10°) that starts failing is a regression to flag, not a partial win.

## Risks

| Risk | Mitigation |
|---|---|
| Wider roll RSI → clean tracking never solves | Min criterion #4 gates it; narrower roll is the pre-declared fallback |
| Roll basin not support-bounded (fails at ±10°) | Forward-check routes to Proposal 2/3, not more roll RSI |
| Yaw (±11.5°) confounds the roll read | Unchanged from rsi_v1 (already part of the adopted value); roll/pitch-only follow-up remains available if it muddies the read |
| rsi_v1 module mutated | Avoided — refactor is behavior-preserving; roll-widen lives in a **new** `mimic_stand_rsi_wide.py`; rsi_v1 test unchanged |
| `reset_noise` missing / wrong in `resolved_configs.pt` | From-scratch run + post-launch config-wired assert on `[0.2,0.1,0.2]` |
| Treating margin green as Phase 2 | Margin green = no obvious failure; Phase 2 exit is a separate PRD gate |

## Artifacts map

| Path | Contents |
|---|---|
| `configs/experiment/mimic_stand_rsi.py` | Refactored to expose `make_configure_robot_and_simulator` (rsi_v1 behavior unchanged) |
| `configs/experiment/mimic_stand_rsi_wide.py` | Roll-widen variant experiment (new) |
| `runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt` | Reused single-clip MotionLib (admitted) |
| `runs/stand_short_probe_idle_hands_on_back_rsi_v2/` | Training run (checkpoint, TB, `resolved_configs`) |
| `runs/eval/stand_short_probe_idle_hands_on_back_rsi_v2/` | Post-training eval artifacts (det, visual, margin) |

## Ledger

- **New row** after post-training gates: `stand_short_probe_idle_hands_on_back_rsi_v2`.
- **Decisions** must state: single-variable = roll component of `root_rot_noise`
  (0.1→0.2); comparison vs rsi_v1 (clean tracking + margin basin side-by-side,
  especially roll ±5°/±10°); whether the roll-support hypothesis is confirmed;
  Phase 2 still unclaimed unless the stretch margin criterion is met.
- The `mimic_stand_rsi.py` refactor / `mimic_stand_rsi_wide.py` / test additions are
  **not** ledger rows (implementation work — recorded in the plan and commit).

## Next step after approval

Invoke **writing-plans** → `docs/superpowers/plans/2026-07-14-stand-init-roll-widen-rsi.md`
(behavior-preserving RSI refactor + new roll-widen module + tests → pre-flight gates →
launch → post-training gate ladder → ledger + margin side-by-side read).
