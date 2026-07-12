# Post-Training Training-Quality Gate — Design & Open Questions

Date: 2026-07-12. Design spec (blocked on run #1 for the baseline artifact). Investigation
record, not a run-ledger row. Companion to the gate-trim work
(`2026-07-12-gate-suite-trim-to-training-quality.md`) and audit
(`2026-07-12-stage1-gate-suite-audit.md`).

## Purpose

Build the one gate the audit says we must keep but which **does not exist yet**: a run-metrics →
pass/fail evaluator that answers *"did the policy actually learn?"* against `GateProfile`
thresholds. This spec records the **verified logging surface** (so the eventual plan has no
guesswork) and the **open design decisions** that genuinely cannot be resolved until run #1
produces metrics + a baseline.

## Verified logging surface (from the vendored checkout @ `d85bc21`)

Note: `third_party/` is gitignored, so `Grep`/`Glob` skip it — these were confirmed with shell
`rg --no-ignore` and `Read`. Cite the file if re-verifying.

**Persistence — the load-bearing finding:** ProtoMotions logs via Lightning
`fabric.log_dict(aggregated_log_dict, step=current_epoch)`
(`protomotions/agents/base_agent/agent.py:1088`). The sinks are Fabric loggers
(**TensorBoard and/or wandb**). **There is no `metrics.jsonl`.** Our `ppo_diagnostics.py`
docstring and the earlier profile comments referenced a `metrics.jsonl` that the stack does not
produce. The gate must either (a) add a JSONL logger callback, (b) parse TensorBoard event
files, or (c) read the wandb run — see Open Question 1.

**Verified metric keys** (exact strings the gate would read):

| Profile field | Logged key(s) | Source | Notes |
|---|---|---|---|
| `explained_variance_min` | `critic/explained_variance` | `agents/ppo/agent.py:639` | scalar, per epoch |
| (tracking) `tracking_offbaseline_gt_error_max` | `eval/gt_error/mean` (+ `/max`,`/min`,`/failure_rate`) | `agents/evaluators/base_evaluator.py:268` | global-translation (body-pos) error; success threshold 0.5 m via `gt_error_factory(threshold=0.5)` in `examples/experiments/mimic/mlp.py:173` |
| (tracking, aux) | `eval/gr_error/mean`, `eval/max_joint_error/mean` | same | rotation + worst-joint error |
| (health) | `eval/success_rate`, `eval/num_evaluated` | `base_evaluator.py:248` | success = gt_error under threshold |
| `action_std_drift_max` | `actor/std_mean` | `agents/ppo/agent.py:507` | **already logged** — not "derived", contrary to `ppo_diagnostics.py` |
| (KL, mean) | `actor/kl`, `actor/approx_kl` | `agents/ppo/agent.py:525,500` | **mean over dims only** |
| `kl_max_per_dim` | **NOT LOGGED ANYWHERE** | — | vendored PPO exposes only mean KL; see Open Question 3 |

**Eval cadence:** the `MimicEvaluator` runs every `eval_metrics_every` epochs
(`MimicEvaluatorConfig`), deterministic (mean action), on fixed motions — this is exactly the
"deterministic eval = the deployable policy" gate the post-run-analysis rule wants. `eval/*` keys
therefore appear only on eval epochs, not every epoch.

## What this means for the plan

- Two profile fields map cleanly to logged scalars (`explained_variance_min` →
  `critic/explained_variance`; `action_std_drift_max` → `actor/std_mean` trajectory).
- The tracking gate maps to `eval/gt_error/mean` — but "**vs baseline**"
  (`tracking_offbaseline_gt_error_max` is a delta) is unimplementable on run #1 because there is
  no baseline yet. Run #1's tracking gate can only be an **absolute** bound + a **slope** check
  (is gt_error decreasing?), with the vs-baseline form activated from run #2.
- `kl_max_per_dim` has no data source. Either drop it, or add a per-dim KL log — which touches the
  PPO update loop. Since "no vendor edits" is a hard rule, per-dim KL would have to be computed in
  a tracked callback/extension, not by editing `agents/ppo/agent.py`.

## Open questions (must resolve before/with run #1 — not guessable now)

1. **Metric persistence mechanism.** Add a lightweight JSONL logger callback (cleanest, one
   tracked file, no external dep) vs. parse TB event files (brittle, tag-name coupling) vs. wandb
   API (adds a network/service dep). *Leaning:* JSONL callback in `knockout/protomotions_ext/`,
   wired as a Fabric logger — but confirm ProtoMotions' logger-registration seam first.
2. **Baseline artifact shape + bootstrap.** What exactly is pinned after an accepted run (best
   `eval/gt_error/mean`, EV band, success_rate, `actor/std_mean` band, termination split?) and
   where does it live (`runs/eval/baselines/<gate_version>.json`?). Run #1 has no baseline → the
   gate must run in an "establish baseline" mode that only checks absolute floors + slope.
3. **`kl_max_per_dim` — keep or drop.** Is concentrated-gradient instability (lessons 6.11/5.9) a
   real risk for plain-PPO Mimic on soma23, worth a tracked per-dim-KL extension? Or drop the
   field until a run shows mean-KL-healthy-but-collapsing behavior? *Leaning:* drop from the v1
   gate, re-add only if a collapse appears — no speculative instrumentation.
4. **Pass/fail vs advisory on the short probe.** The short probe (150 epochs) may be too short for
   `eval/gt_error` to cross an absolute bar. Is the short-probe gate "not regressing / slope
   negative" (advisory) while the full run is the hard gate? (Matches protocol Stage-2 vs Stage-3
   intent.)
5. **Absolute thresholds for run #1.** `explained_variance_min=0.30`, `action_std_drift_max=0.50`
   are declared but underived. Confirm/re-derive against run #1's first stable epochs (the same
   discipline the audit applied to the retired rig thresholds) before they hard-block.

## Task skeleton (to expand into a full plan AFTER run #1 exists)

1. JSONL metrics logger callback (`knockout/protomotions_ext/`) + test that it captures the
   verified keys from a synthetic `log_dict`.
2. `GateProfile`-driven evaluator: read a run's metric history → `SuiteResult` with per-field
   pass/fail. TDD with a fixture metric file (corrupt-first: a regressing run must fail loud).
3. Baseline artifact writer/reader + "establish baseline" mode for run #1.
4. Wire the evaluator into `launch_stand_short_probe` (advisory) and a full-run post-gate (hard).
5. Reconcile `ppo_diagnostics.py` (`action_std` is logged as `actor/std_mean`; resolve
   `kl_max_per_dim`).
6. Update `eval-gates-catalog.md` (mark the training-quality gate built) + protocol rule.

## Why this is a spec, not yet a bite-sized plan

The writing-plans skill forbids placeholder steps. Tasks 2–4 above cannot be written to that bar
without (a) the chosen persistence mechanism (OQ1) and (b) a real metric file from run #1 to
fixture against and to pin the baseline (OQ2, OQ5). This spec de-risks all the *discoverable*
unknowns now (keys, persistence, the per-dim-KL gap) so the post-run plan is mechanical.
