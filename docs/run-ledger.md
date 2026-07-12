# Run Ledger

**Scope: full training runs only** (Stage 3 of the pre-run gate ladder in `training-execution-protocols.mdc` — an actual PPO/imitation training run on the real backend). Not for implementation work, eval-gate builds, refactors, spikes, or any other code change or investigation, however verified — those belong in commit messages, the plan/spec's own writeup, or `docs/lessons-learned.md` if the lesson is generic and reusable. One row per run: **Run | Change | Key result | Verdict**, plus a short Decisions entry (confirmed root cause, what was ruled out, next-step decision — no next-run proposals here, those go in a spec file).

This is a fresh start — see `docs/eval-gates-catalog.md` and `docs/lessons-learned.md` for institutional knowledge carried over from the prior project. Pre-training investigations (SOMA-stack spike, DOF sign-bug fix, clip-admission gate revalidation/calibration) are recorded in their own specs under `docs/superpowers/specs/` rather than here.

---

| Run | Change | Key result | Verdict |
|---|---|---|---|
| `stand_short_probe_idle_loop_v1` | First plain-Mimic PPO short probe on soma23 + Genesis (`configs/experiment/mimic_stand.py`, gate profile `stand_readiness_v1`). Single admitted clip `obese_idle_loop_max_001__A086_M` via `runs/stand_probe/idle_loop_v1/stand_motion.pt`. Target 150 epochs (`SHORT_PROBE_EPOCHS`); launcher override `agent.training_max_steps=3686400` (epoch math bug — see Decisions). | **112 epochs** (epochs 0–111). Training TB (epoch 112): `info/episode_length` 5.6 → **54.3**; `env/scaled_r/gt_rew_mean` **0.43 → 0.42** (flat); `critic/explained_variance` **0.95**; `actor/approx_kl` 0.004. **Post-hoc deterministic eval** (`tools/eval/eval_checkpoint.py`): `eval/gt_error/mean` **1.069** (threshold 0.45); `eval/success_rate` **0.0**. **Visual** (`runs/eval/stand_short_probe_idle_loop_v1/visual/`): pronounced forward lean / crouched posture — not upright idle. **Training-quality gate** (advisory): tracking FAIL, EV PASS; `actor/std_mean` not in TB (σ-drift check skipped). | **FAIL** — survival rose (`ep_len` 5.6→54.3) but deployable tracking did not improve (`gt_error` 1.07 m, 0% success); visual confirms non-idle lean. |

**Decisions (`stand_short_probe_idle_loop_v1`):**

- **Why 112 not 150 (confirmed):** Not early termination or crash — `max_epochs = training_max_steps // num_envs // num_steps = 3686400 // 1024 // 32 = 112`. Launcher computed `training_max_steps` assuming `num_steps=24` but did **not** override resolved `agent.num_steps=32` (PPO default from `mlp.py`). Run exited cleanly at epoch 111 (last collect/train cycle). **Fixed** in `tools/train/launch_stand_short_probe.py` (override both `agent.num_steps` and `agent.training_max_steps`; default `num_steps=32`).
- **Ruled out:** OOM/kill (exit 0, checkpoint saved); critic collapse (`explained_variance` ≈ 0.95); reward coef drift (plain-Mimic recipe, no overrides); optimizer blow-up (`actor/approx_kl` ≈ 0.004).
- **Exploitable optimum (inference):** Longer episodes without tracking improvement — policy farms survival while `gt_rew_mean` stays flat; deterministic eval shows large global translation error (1.07 m) with 0% success under 0.5 m threshold.
- **Artifacts:** `runs/stand_short_probe_idle_loop_v1/` (checkpoint, configs, TB); post-training: `runs/eval/stand_short_probe_idle_loop_v1/deterministic_eval.json`, `visual/{front,side}.mp4`, `training_quality.json`.
- **Follow-ups:** All four blocking items **done** (deterministic eval, visual, launcher fix, TB training-quality gate). Next-run proposals belong in a spec — not here.
