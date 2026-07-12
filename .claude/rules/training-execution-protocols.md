# Training Execution protocols

Pre-run mechanics for the ProtoMotions imitation stack: eliminate obvious failure cheaply before a full run, then record it. (Macro gate / mode / stop-switch tripwire live in `post-run-analysis`; reward design, termination, and run-protocol fields live in the pipeline spec.)

## 1. Gate model (hard block, pre-training → train → post-training)

**Stance: gates ELIMINATE obvious failure; they do NOT predict success. "Green" = "no obvious failure found," never "this will work."**

**Design principle — the tracking-quality metric is the universal backstop.** A bad rig, pose, or physics manifests as bad motion-tracking, so the post-training tracking gate catches it. Separate rig/pose/physics *premise-checks* (zero-action equilibrium hold, torque saturation, sole-flatness, stabilizability, etc.) are **retired** — audit `docs/superpowers/specs/2026-07-12-stage1-gate-suite-audit.md`. Only gates that catch what the tracking metric *cannot self-detect* — a corrupt observation or a corrupt clip — are additionally required pre-training.

### Pre-training gates (before spending training compute)

| Gate | When | Pass signal |
|---|---|---|
| **Config-wired** | Every run | changed knob present in `resolved_configs.pt` (resume ignores `--overrides`) |
| **Obs-faithfulness** (`suites/obs_faithfulness.py`) | Once per rig/env change | quaternion-once (wxyz↔xyzw), DOF order matches `KinematicInfo`, forced-tilt projected gravity, post-reset contact non-zero, contact buffer common-ordered |
| **Clip-admission — data-correctness** (`suites/clip_admission.py`) | Once per clip-set | finite motion data, bone-length invariant, load-fidelity (orientation-space), reference-contacts present, left/right handedness |

**Optional (non-blocking):** Stage-0 replay — re-score a saved rollout through pure MdpComponents for non-dynamics changes only (reward weights, thresholds, obs layout). Invalid for dynamics changes (`action_scale`, PD/`control_info`, default pose, sim params).

### Post-training gates (require run metrics — "did the policy actually learn?")

| Gate | When | Pass signal |
|---|---|---|
| **Training-quality metrics** *(evaluator: separate plan after run #1)* | Short probe + full run | motion-tracking error vs baseline, `explained_variance ≥ min`, `kl_max_per_dim ≤ cap`, `action_std` drift ≤ cap |
| **Visual gate** | Full run (mandatory) | rendered rollout looks right — never substituted by a green metric |

**Baseline artifact:** post-training gates compare against a versioned baseline (best checkpoint + bands: per-term reward share, tracking-error @ iter≈100, termination split), re-pinned on every accepted full run; record which version was compared.

**Assertion discipline:** each check maps to a real past bug, checks **wiring not values** where possible (an off-distribution early policy must not trip it), and **asserts it ran on the real training backend** (Genesis) — never the MuJoCo CPU eval backend or a shape fixture. Hard-crash in short-lived eval/diag tools; warn-once + flag in the training hot loop (never kill a long run). Validate the validator: write the corrupt-input test first (must fail loud), then the valid case passes.

## 2. Smoke test

ProtoMotions short rollout (no full training); confirm green before the full cycle.

## 2.1 Run artifact paths (non-negotiable)

**All training run outputs live under `runs/<experiment_name>/`** — checkpoints, `resolved_configs.pt`, TensorBoard event files, `train.log`, motion digests. **Never store run logs or training artifacts inside `third_party/`** (vendored checkout must stay pristine and gitignored-artifact-free).

ProtoMotions `train_agent.py` hardcodes `results/<experiment_name>` relative to its cwd; launchers must **symlink** `third_party/ProtoMotions/results/<experiment_name>` → `runs/<experiment_name>` before starting training so the vendored path is never the real write target.

## 3. Ledger entry — after every run

One run-log row (**Run | Change | Key result | Verdict**) + one Decisions entry (3–5 bullets: confirmed root cause, what was ruled out, next-run decision).
- **Change:** single variable + run dir. State any baseline restores as "not the variable."
- **Key result:** tracking-metric peak/final + the 2–3 metrics that tell the story (EV, max-KL, σ, det-vs-stoch). NOT ep_len as the headline.
- **Verdict:** one phrase + tag — e.g. `PARTIAL — clips valid; tracking plateau unresolved`.
- **Never in the ledger:** next-run proposals (→ spec file), verbose findings, analysis narrative. Raw data lives in `metrics.jsonl` / logger.
