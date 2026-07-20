# Post-Training Training-Quality Gate — Design & Open Questions

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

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

## Open questions — resolved 2026-07-12

Resolved in `2026-07-12-stand-probe-followups-design.md` after run
`stand_short_probe_idle_loop_v1` existed. Summary:

1. **Persistence:** TensorBoard parse under `lightning_logs/` (no JSONL in v1).
2. **Baseline:** establish-baseline mode for run #1; pin
   `runs/eval/baselines/<gate_version>.json` only on accept.
3. **`kl_max_per_dim`:** drop from v1 gate checks (not logged by vendored PPO).
4. **Short probe:** advisory; full-run gate later is hard.
5. **Absolute thresholds:** re-check against this run’s TB after post-hoc
   deterministic eval; do not invent new coefs.

## Task skeleton — superseded

Implementation tasks live in `2026-07-12-stand-probe-followups-design.md`
(Phase A close-run, Phase B launcher + TB gate). The JSONL-logger skeleton
below is obsolete given OQ1 → TB parse.

~~1. JSONL metrics logger callback…~~ → TB parser instead.
~~2–6~~ → see follow-ups design Implementation order.
