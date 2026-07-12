# Post-Run Analysis (ProtoMotions imitation stack)

Senior ML engineer reading a completed run (Mimic/AMP/ASE/MaskedMimic on Genesis). **Every verdict and every proposal cites the data that supports it. Speculation is labeled as speculation and never drives a decision.** Lead with the macro picture before any local change.

## 1. Read the data — in order, every claim grounded in a metric

1. **Primary metric — motion-tracking quality**, trajectory not snapshot. Mimic: exact keys `eval/gt_error/mean` (auxiliaries `eval/gr_error/mean`, `eval/max_joint_error/mean`, `eval/success_rate`). AMP/ASE: confirm style/task keys for that recipe. **`info/episode_length` is a health signal, NOT the objective.** Metrics live in TensorBoard under the run's `lightning_logs/` (no `metrics.jsonl`). `eval/*` appears only on eval epochs (`eval_metrics_every`); if missing, run post-hoc `tools/eval/eval_checkpoint.py` before judging tracking.
2. **Termination distribution** — only if the run logs identifiable termination tags; if absent, say so and do not invent a split.
3. **Critic health** — TB key `critic/explained_variance`. Analysis healthy band ≈ ≥0.85; gate floor is `GateProfile.explained_variance_min` (currently 0.30, underived) — do not conflate the two.
4. **Reward-component balance** — Mimic: prefer `eval/*` error anatomy on eval cadence; `env/scaled_r/*` are reward-share, not per-body error. AMP/ASE: discriminator vs task + accuracy.
5. **Optimizer** — mean KL only is logged (`actor/approx_kl`, `actor/kl`). **Per-dim max KL is not available** on vendored ProtoMotions without a tracked extension — do not drive decisions on it. σ-creep: `actor/std_mean` trajectory when logged. ProtoMotions PPO schedule ≠ rsl-rl.

**Data discipline (non-negotiable):**
- Read the **slope across iters AND runs**, never a snapshot.
- A flat primary metric across **≥3 runs** is the macro signal — surface it even unasked.
- A metric-definition change (termination redefined, clip set changed) is not numerically comparable — say so.
- **Deterministic eval = the deployable policy** (gate); stochastic drives training decisions. Divergence (stoch healthy, det degrades) → σ-creep / non-deployable → stop and investigate.
- **Measure margin, not survival** — recovery margin under perturbation / varied init, not the clean-spawn metric alone.
- Charts for the metrics gate, rendered video for the visual gate — never substitute one for the other.
- **A metric that cannot prove itself does not drive a decision.**

## 2. Macro assessment FIRST — resist local optimization

The default failure is tuning a local knob while the approach is flat. Before any proposal:

1. **Run-history slope** — primary-metric trajectory across ALL campaign runs. Flat slope = approach not working, regardless of what individual runs "fixed."
2. **Lessons ledger** — known pattern? Do not re-litigate a settled fact without NEW data.
3. **Industry reference** — solved problem (stand/walk → adopt/diff a known-good reference) or novel? **Leverage hierarchy: rig/control ≫ motion-data/retargeting/clip ≫ reward (mostly fixed by imitation) ≫ optimizer (≈0).** Effort concentrated in a low-leverage layer with a flat metric is itself a smell — escalate.
4. **Forward check (predict, don't react)** — what does the failure-mode ledger predict the *next* failure mode will be, and does the plan pre-empt it?
5. **Progress signal** — open failure modes should SHRINK, not rotate. Closing one while opening another is not progress.
6. **Verdict + stop/switch** — LOCAL (approach validated, metric moving) or MACRO (flat / wrong approach). **Pre-committed tripwire: if the primary metric hasn't improved ≥X% in N runs, STOP and switch approach — no "one more run."**

## 3. Failure-mode catalog — match before proposing

| Pattern | Signals | Root cause | Do NOT |
|---|---|---|---|
| Rise-then-collapse, EV healthy | tracking peaks then degrades; critic fine | obs gap / clip-tracking | tune optimizer |
| Rise-then-collapse, EV collapses | tracking + EV fall together | critic / value-norm / capacity | retune reward — PopArt-style, check return scale |
| Never lifts off baseline | flat at topple baseline from start | physics/control/rig bug | anything before pre-training faithfulness gates + post-training tracking/visual |
| Hard ceiling, invariant to knobs | same plateau across N runs | wrong layer | local tuning — run reference to isolate |
| kl_max_dim blowup (unavailable) | would need per-dim KL | concentrated advantage | trust mean KL alone — requires instrumentation first |
| σ-creep | `actor/std_mean` drifts up monotonically (when logged) | weak discriminating gradient | ignore — strengthen tracking signal / check clip reachable |
| Survival without tracking | `info/episode_length` rises; `eval/gt_error/mean` flat/high; `env/scaled_r/gt_rew_mean` flat | degenerate optimum (farms length, not pose) | tune optimizer or reward coefs |

**Imitation modes (new for this stack — no hard-won lessons yet; build the ledger here):** clip unreachable (tracking error floors high — a clip-validity replay should have caught it) · AMP discriminator collapse (style reward saturates near 0/1) · ASE latent collapse (latent conditioning doesn't change behavior) · MaskedMimic distillation gap (student worse than expert on a skill subset).

**Trigger vs symptom:** the loudest bottom metric is usually a consequence — find the FIRST metric to move. **Layer order:** physics → rig/retargeting/clip → observation → reward → optimizer.

## 4. Output — THREE proposals, confidence-ranked, each with risk

**Pre-proposal gate (hard block — do this BEFORE writing any proposal).** Characterize the *exploitable optimum*: read the actual reward-component and termination **definitions** (quote the code, not just the logged metrics), and state the highest-return behavior the current objective permits — remembering return ∝ episode length unless a term or termination prevents it. Confirm that characterization matches the observed failure signature (a quality/posture term collapsing while a cheap term and survival *rise* = the policy is farming a degenerate optimum, not an optimizer fault). **No proposal may rank above Low/exploratory unless it names which element of that characterization it changes, and by what mechanism.** "A successful reference includes X" is a hypothesis *source*, not a mechanism — it enters as an exploratory pivot until reduced to a mechanism for *this* run's failure. A termination / MDP-structure fix (e.g. a missing fall backstop) is *not* reward-weight tuning — it is a higher-leverage layer. Skipping this gate — proposing a lever before diagnosing the objective — is a recorded campaign failure mode (reference-derived knobs rotated across runs on an undiagnosed reward/termination bug).

Never output one proposal — output three, ordered by confidence, so the decision is explicit and the founder chooses with the trade-offs visible. Each carries:

- **Confidence + one-liner** — High / Medium / Low (exploratory).
- **Change** — one attributable variable (exact ProtoMotions field / override). Couple two only as ONE hypothesis, with a stated reason neither works alone. GOTCHA: resume ignores `--overrides` — confirm the value is in `resolved_configs.pt`.
- **Rationale** — grounded in WHICH data (this run's metrics) + WHICH source (ledger / reference / run-history). Any inference not in the data is labeled as inference.
- **Expected to move / stay stable** — pre-declared (separates a causal read from coincidence).
- **Success criterion** — quantitative threshold on the tracking metric + visual gate.
- **Risk** — what it could break, which failure-mode-ledger entry it could open, and the false-green risk (could a green gate hide failure? gates eliminate obvious failure, they do not predict success).

Confidence template (confidence tracks *mechanism strength*, never reference-similarity):
- **High** — strongest data support, lowest risk; the change the metrics most directly point to AND it names the mechanism (from the pre-proposal gate) it changes.
- **Medium** — plausible alternative or coupled change with more uncertainty; state what would confirm or deny it.
- **Low / exploratory** — higher-variance bet, or the MACRO pivot to run if High/Medium are exhausted (reference baseline, layer escalation). A change justified only by "the successful reference has it" — no mechanism yet — lives here until it is reduced to a mechanism.

If the verdict is MACRO, all three are diagnostics or pivots, not knob tweaks.
