# Training Execution protocols

Pre-run mechanics for the ProtoMotions imitation stack: eliminate obvious failure cheaply before a full run, then record it. (Macro gate / mode / stop-switch tripwire live in `post-run-analysis`; reward design, termination, and run-protocol fields live in the pipeline spec.)

## 1. Pre-run gate ladder (hard block, cheap → expensive)

**Stance: gates ELIMINATE obvious failure as early and cheaply as possible; they do NOT predict success. "Green" = "no obvious failure found," never "this will work."** Eliminate at the earliest stage:

- **Stage 0 — replay (seconds):** re-score a saved rollout through the same pure MdpComponents (no physics step) for reward/termination/obs-layout changes. **Validity domain (critical):** valid ONLY for non-dynamics changes (reward weights, thresholds, obs layout). A dynamics change (`action_scale`, PD/`control_info`, default pose, sim params, decimation) makes a saved trajectory unrepresentative → replay must return **INVALID** (the change starts at Stage 1), never "pass."
- **Stage 1 — zero-action + checkpoint replay under new config (~1–2 min):** probe suite below + replay the best checkpoint under the new config vs the baseline bands.
- **Stage 2 — short training probe (~5 min, ~100–150 iter):** catches "does nothing" / "regresses immediately" vs baseline.
- **Stage 3 — full run:** the only real behavioral test; mandatory visual gate.

**Baseline artifact:** Stage 1/2 compare against a versioned baseline (best checkpoint + bands: per-term reward share, tracking-error @ iter≈100, termination split), re-pinned on every accepted full run; record which version was compared.

Probe suite (Stage 1; run via ProtoMotions harness; failed probe = hard block; < 5 min):

| # | Probe | Pass signal |
|---|---|---|
| 1 | Zero-action hold — measure topple | topple time above min |
| 2 | Bounded random-action — NaN/Inf check | zero NaN/Inf, no explosion |
| 3 | Joint-limit clamp vs MJCF | zero clamped (or documented offset) |
| 4 | Torque saturation under zero action | no joint saturates |
| 5 | Contact-force noise floor | max upper-body force ≪ termination threshold (calibrates it) |
| 6 | **Equilibrium honesty** — zero-action harness | gate on **LEAN (horizontal projected gravity) over ≥200 steps**, not CoM-at-t=0 alone. "No passive equilibrium" is confirmed — a spawn static-stability check is necessary but NOT sufficient; the policy can delay but not prevent a fall. |
| 7 | Default-pose render (front+side) | plausible standing humanoid |
| 8 | Foot collision geometry | capsule/flat contact, no penetration |
| 9 | **Clip validity** | each clip kinematically replayed on rig: visually sane (no foot-slide/penetration, limb lengths) + pose-error bound. Fail → clip not admitted |
| 10 | **Obs faithfulness** | forced-tilt projected-gravity correct, joint-pos channel matches MJCF order, contact non-zero post-reset, quaternion converted once (Genesis entity is wxyz; ProtoMotions' common API is xyzw) |
| 11 | **Config-wired** | the changed knob is present in `resolved_configs.pt` (resume ignores `--overrides`) |

**Assertion discipline:** each check maps to a real past bug, checks **wiring not values** where possible (an off-distribution early policy must not trip it), and **asserts it ran on the real training backend** (Genesis/IsaacLab) — never the MuJoCo CPU eval backend or a shape fixture (a gate on fake physics certifies against fake physics). Hard-crash in short-lived eval/diag tools; warn-once + flag in the training hot loop (never kill a long run). Validate the validator: write the corrupt-input test first (must fail loud), then the valid case passes.

## 2. Smoke test

ProtoMotions short rollout (no full training); confirm green before the full cycle.

## 3. Ledger entry — after every run

One run-log row (**Run | Change | Key result | Verdict**) + one Decisions entry (3–5 bullets: confirmed root cause, what was ruled out, next-run decision).
- **Change:** single variable + run dir. State any baseline restores as "not the variable."
- **Key result:** tracking-metric peak/final + the 2–3 metrics that tell the story (EV, max-KL, σ, det-vs-stoch). NOT ep_len as the headline.
- **Verdict:** one phrase + tag — e.g. `PARTIAL — clips valid; tracking plateau unresolved`.
- **Never in the ledger:** next-run proposals (→ spec file), verbose findings, analysis narrative. Raw data lives in `metrics.jsonl` / logger.
