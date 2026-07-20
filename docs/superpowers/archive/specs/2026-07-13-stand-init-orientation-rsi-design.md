# Stand init-orientation RSI — training-distribution retrain (design)

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

Date: 2026-07-13
Status: design draft (pending user review → implementation plan)
Builds on: `stand_short_probe_idle_hands_on_back_v1` (upright reference, PARTIAL PASS).
Triggered by: that run's reference-centered margin read — narrow, **roll-sign-asymmetric**
recovery basin that the upright-clip swap did **not** widen (roll_−5 gt 1.24 vs v2 1.25,
near-identical). Clip lean is **ruled out** as the cause; the diagnosed gap is the
**training initialization distribution**, not the clip and not the reward.

## Purpose

Put **root-orientation mass** into the training init distribution so the policy learns to
re-sync tracking from small off-reference roll/pitch displacements — the exact region the
margin eval probes and the current policy cannot recover from. This is a **single-variable**
retrain vs `stand_short_probe_idle_hands_on_back_v1`: **initialization only** (`reset_noise`
orientation), everything else identical.

It tests one hypothesis: **is the roll-asymmetric margin basin init-distribution-limited?**

- If margin recovery widens (roll/pitch ±5° both signs) with clean tracking preserved →
  hypothesis confirmed; the gap was zero orientation mass at init.
- If margin still fails despite orientation RSI → the basin is **not** init-limited
  (recipe/capacity), and the next move is the BeyondMimic recipe escalation — not more RSI.

## Grounding (from `stand_short_probe_idle_hands_on_back_v1`, do not re-litigate)

- **Clean tracking is solved and deployable**: det `gt_error` 0.072 m, success 1.0, upright
  arms-on-back visual. Breakthrough cliff epochs 200→250. Not touched by this spec.
- **The failure is orientation-*direction* sensitivity, not a topple**: `roll_-5` ends with
  post-kick `pg` 0.0538 (≈ clean upright 0.057) yet `gt_error/mean` 1.24, bimodal
  (min 0.056 / max 1.61). Body upright, tracking desynced — a basin-of-attraction failure.
- **Invariant across the clip swap**: v2 (leaned) and hands_on_back (upright) roll basins are
  near-identical (roll_−5 gt 1.248 vs 1.240). "Hard ceiling invariant to the knob" ⇒ wrong
  layer was being tuned (clip); the layer is the init distribution.
- **Exploitable-optimum characterization**: sole termination `tracking_error` (>0.5 m body
  error; `terminate_mean` ≡ `tracking_error_mean` in TB); dense exp-MSE tracking reward;
  init = exact clip reference pose (`root_rot_noise` = 0). Zero gradient toward recovering
  from an off-reference orientation, because the MDP never presents one. This spec changes
  exactly that MDP-structure element — **not** a reward term.

## Decisions (locked)

| Field | Value |
|---|---|
| **Run id** | `stand_short_probe_idle_hands_on_back_rsi_v1` |
| **Change vs prior run** | Add `robot_config.reset_noise` with **`root_rot_noise=[0.1, 0.1, 0.2]` rad only** |
| **Clip** | `idle_hands_on_back_start_001__A268_M` — **same motion file** as `stand_short_probe_idle_hands_on_back_v1` (`runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt`) |
| **Mechanism** | Built-in ProtoMotions RSI (`RobotNoiseConfig.root_rot_noise`, world-Euler, applied in `BaseEnv.reset`) — **Approach A** |
| **Magnitude** | `root_rot_noise=[0.1, 0.1, 0.2]` rad = roll ±5.7°, pitch ±5.7°, yaw ±11.5° (uniform), matching the BeyondMimic reference (`mlp_bm_l2c2.py`) `root_rot_noise` value |
| **Other `reset_noise` fields** | **Default 0** (`dof_pos_noise`, `root_pos_noise`, `root_vel_noise`, `root_ang_vel_noise`) — see deviation note below |
| **Domain randomization** | **None** (not added) |
| **Recipe** | Plain Mimic — vendored `mlp.py` reward/shape **verbatim** (no coef/shape change) |
| **Backend** | Genesis (`genesis-world==1.0.0`) |
| **Gate profile** | `stand_readiness_v1` (selected, not defined) |
| **Epochs** | `SHORT_PROBE_EPOCHS = 500` from `configs/experiment/mimic_stand.py` |
| **Launcher overrides** | `agent.num_steps=32`, derived `training_max_steps`, `eval_metrics_every=50` (same trio as prior runs) |
| **num_envs / batch** | 1024 / 16384 |
| **Resume** | **No** — new init distribution ⇒ train from scratch; new `resolved_configs.pt` bakes `reset_noise` (avoids resume-ignores-`--overrides`) |

### Deviation note (recorded, not a silent choice)

The reference `mlp_bm_l2c2.py` `reset_noise` is a **full block** (`dof_pos_noise=0.1`,
`root_pos_noise`, `root_rot_noise`, `root_vel_noise`, `root_ang_vel_noise`) **plus** domain
randomization (action noise, friction, CoM). We deliberately adopt **`root_rot_noise` only**
because the diagnosed failure is orientation-direction sensitivity (see Grounding); adding
dof/pos/vel/ang-vel noise or DR would change ≥5 variables at once and break the single-variable
read of "does orientation init mass widen the roll basin?" If this run confirms the mechanism
but under-recovers, broadening to the fuller reference block is a **follow-up** spec, not this one.

## Single-variable discipline

**Changed vs `stand_short_probe_idle_hands_on_back_v1`:** `robot_config.reset_noise`
(`root_rot_noise=[0.1, 0.1, 0.2]`, all other noise fields 0).

**Unchanged (must match the prior run):**

- Clip / motion file / provenance (identical `stand_motion.pt`)
- Reward + termination layout (plain-Mimic MDP; vendored `mlp.py` verbatim)
- PPO hyperparams, epoch trio (`num_steps=32`, 500 epochs, `eval_metrics_every=50`)
- Robot config / MJCF / `control_info`; Genesis sim params
- `init_start_prob=0.2`, `resample_on_reset=True` (vendored defaults)

**Explicitly out of scope (separate specs):**

- Fuller reference `reset_noise` block (dof/pos/vel/ang-vel) or domain randomization
- BeyondMimic recipe swap (`mlp_bm_l2c2.py`) — the recipe-layer escalation if RSI fails
- Body-axis / margin-eval-consistent training kick (Approach B — rejected as false-green risk)
- Second clip, reward coef/shape, Phase 2 stand-exit claim

## Mechanism (how the change is wired — no vendor edits)

`configs/experiment/mimic_stand.py` currently **re-exports** `configure_robot_and_simulator`
from vendored `mlp.py` verbatim, and `tests/train/test_mimic_stand_experiment.py` asserts that
identity. To keep the clean baseline intact for control runs, the RSI variant gets its **own
composition home**:

| Path | Change |
|---|---|
| `configs/experiment/mimic_stand_rsi.py` **(new)** | Re-import `env_config`, `agent_config`, `motion_lib_config`, `scene_lib_config`, `SHORT_PROBE_EPOCHS`, `build_train_overrides`, `GATE_PROFILE`, etc. from `mimic_stand`. Define a **local** `configure_robot_and_simulator` that calls the vendored one, then sets `robot_cfg.reset_noise = RobotNoiseConfig(root_rot_noise=[0.1, 0.1, 0.2])`. Import `RobotNoiseConfig` from `protomotions.simulator.base_simulator.config` (confirm path at implementation). |
| `tools/train/launch_stand_short_probe.py` | Generalize hardcoded `experiment_path` (line 95) to an `--experiment-module` arg **defaulting to `configs/experiment/mimic_stand.py`** (baseline behavior unchanged); point the RSI run at `configs/experiment/mimic_stand_rsi.py`. |
| `tests/train/` | New test for `mimic_stand_rsi`: asserts it wraps the vendored recipe (calls vendored `configure_robot_and_simulator`) **and** sets `reset_noise.root_rot_noise == [0.1, 0.1, 0.2]` with all other noise fields 0/None (single-variable). Leave the existing `test_mimic_stand_experiment.py` identity assertion **unchanged** (baseline still verbatim). |

`reset_noise` is applied in `BaseEnv.reset` (`third_party/.../base_env/env.py:~1167`) via
`apply_reset_noise` → world-Euler `quat_mul(euler_noise, ref_rot)`. It is resolved into
`resolved_configs.pt` by `train_agent.py` (config-time, not a CLI override).

## Held-out margin guarantee (why this is not a false green)

The margin eval is a **genuine held-out test** by construction, for two independent reasons:

1. **Frame + distribution mismatch.** Training noise is **world-Euler, continuous, uniform**
   on all three axes; the margin eval applies **discrete body-axis** roll/pitch kicks
   (`compose_reference_root_kick`, reference-centered) at fixed {5,10,15}°. Different operator,
   different frame — the policy is not trained on the eval's perturbation.
2. **Eval disables `reset_noise`.** `agents/evaluators/base_evaluator.py` sets
   `robot_config.reset_noise = None` (and `_push_enabled=False`) during `evaluate()`, so det
   eval and margin eval both spawn on the **clean** reference pose. The margin kick is then the
   only perturbation — measuring recovery, not memorized init noise.

## Pre-training gates (before launch — `training-execution-protocols.mdc` §1)

Rig / env / clip unchanged from `stand_short_probe_idle_hands_on_back_v1`; only `reset_noise` added.

| Gate | Status / action |
|---|---|
| **Clip admission** | **Reuse** — identical `stand_motion.pt` + provenance sidecar already admitted (`admission_passed: true`); no rebuild |
| **Stand membership** | **Reuse** — same clip |
| **Obs-faithfulness** | Rig/env unchanged; if last obs-faithfulness predates the current soma23 port, re-run `suites/obs_faithfulness.py` on Genesis; hard stop on any FAIL |
| **Config-wired** | **Post-launch assert** on `resolved_configs.pt`: `reset_noise.root_rot_noise == [0.1, 0.1, 0.2]`; all other `reset_noise` fields 0; `num_steps=32`; `training_max_steps` → exactly 500 epochs; `eval_metrics_every=50`; motion digest matches `stand_motion.sha256` |

## Launch command

```bash
source .venv_wsl/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH

python tools/train/launch_stand_short_probe.py \
  --stand-motion runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt \
  --experiment-module configs/experiment/mimic_stand_rsi.py \
  --experiment-name stand_short_probe_idle_hands_on_back_rsi_v1 \
  --num-envs 1024 \
  --num-steps 32 \
  --batch-size 16384
```

## Post-training gates (after run — execute in order, hard stop on obvious failure)

Record artifacts under `runs/eval/stand_short_probe_idle_hands_on_back_rsi_v1/`.

| Step | Tool / artifact | Pass signal |
|---|---|---|
| 1. Training-quality (advisory) | `tools/eval/check_training_quality.py` | `eval/gt_error/mean` slope; `critic/explained_variance` health; **watch for clean-tracking regression** (RSI too aggressive → rise-then-plateau) |
| 2. Deterministic eval | `tools/eval/eval_checkpoint.py` | `eval/gt_error/mean` ≤ 0.45 m; `eval/success_rate` = 1.0 |
| 3. Policy visual | `tools/eval/render_policy.py` | Human: upright idle; no plank topple; arms-on-back acceptable |
| 4. Margin eval | `tools/eval/eval_margin.py --render-worst` | `kick_frame: reference_body`; clean δ=0 reproduces det-eval; read recovery basin vs the no-RSI table |

## Success criteria (this probe)

**Minimum (do not regress the deployable policy):**

1. Run completes 500 epochs without NaN/crash.
2. Det eval: `eval/gt_error/mean` ≤ **0.45 m**, `eval/success_rate` = **1.0**.
3. Visual: upright stand (human).
4. Clean tracking not materially worse than the no-RSI run (`gt_error` stays ≲ ~0.12 m,
   success 1.0) — guards against RSI collapsing the clean optimum.

**Stretch (the point of the run):**

5. Reference-centered margin: recovery at **roll and pitch ±5° both signs**
   (success 1.0, `gt_error` < 0.45 m). Ideally ±10°.
6. Roll-sign asymmetry materially reduced vs the `stand_short_probe_idle_hands_on_back_v1`
   basin (side-by-side table in ledger Decisions).

**Does NOT claim:** Phase 2 stand exit, deployable combat policy, or that RSI is the final
init distribution — only whether orientation init mass widens the basin.

## Forward check (predict, don't react)

Pre-declared next failure modes and the pre-emption:

- **Clean tracking degrades (rise-then-plateau).** RSI ±5.7° roll/pitch may be too aggressive
  for a from-scratch plain-Mimic stand. Watch the in-run `eval/gt_error/mean` slope; if it
  plateaus above the no-RSI 0.072 without a clean solve, the follow-up is **narrower** RSI
  (e.g. `[0.05, 0.05, 0.1]`), not wider.
- **Margin still fails despite RSI.** Then the basin is **not** init-limited → escalate the
  **layer** to the BeyondMimic recipe (`mlp_bm_l2c2.py`, pure PPO, heading-invariant), the
  Low/exploratory proposal from the post-run analysis — a recipe swap, not more RSI.
- **Progress-signal check:** an open failure mode should shrink, not rotate. If roll ±5°
  recovers but a *new* failure appears at previously-passing pitch ±5°, that is a regression
  to flag, not a partial win.

## Risks

| Risk | Mitigation |
|---|---|
| RSI too wide → clean tracking never solves | Min criterion #4 gates it; narrower RSI is the pre-declared fallback |
| World-Euler RSI ≠ body-axis margin kick (semantic mismatch) | Intended — it is the held-out property; upright clip (`pg`≈0.057) keeps the two frames close near δ=0 |
| Yaw noise (±11.5°) confounds the roll/pitch read | Recorded; yaw is part of the adopted reference value and also tests the heading-tied-basin hypothesis; if it muddies the read, roll/pitch-only `[0.1,0.1,0]` is a clean follow-up |
| Baseline experiment mutated | Avoided — RSI lives in a **new** `mimic_stand_rsi.py`; `mimic_stand.py` stays verbatim, its identity test unchanged |
| `reset_noise` missing from `resolved_configs.pt` | From-scratch run + post-launch config-wired assert |
| Treating margin green as Phase 2 | Margin green = no obvious failure; Phase 2 exit is a separate PRD gate |

## Artifacts map

| Path | Contents |
|---|---|
| `configs/experiment/mimic_stand_rsi.py` | RSI variant experiment (new) |
| `runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt` | Reused single-clip MotionLib (admitted) |
| `runs/stand_short_probe_idle_hands_on_back_rsi_v1/` | Training run (checkpoint, TB, `resolved_configs`) |
| `runs/eval/stand_short_probe_idle_hands_on_back_rsi_v1/` | Post-training eval artifacts (det, visual, margin) |

## Ledger

- **New row** after post-training gates: `stand_short_probe_idle_hands_on_back_rsi_v1`.
- **Decisions** must state: single-variable = `reset_noise.root_rot_noise` only; comparison vs
  `stand_short_probe_idle_hands_on_back_v1` (clean tracking + margin basin side-by-side);
  whether the init-distribution hypothesis is confirmed; Phase 2 still unclaimed unless the
  stretch margin criterion is met.

The `mimic_stand_rsi.py` / launcher change is **not** a ledger row (implementation work —
recorded in the plan and commit).

## Next step after approval

Invoke **writing-plans** → `docs/superpowers/plans/2026-07-13-stand-init-orientation-rsi.md`
(experiment module + launcher generalization + tests → pre-flight gates → launch → post-training
gate ladder → ledger + margin side-by-side read).
