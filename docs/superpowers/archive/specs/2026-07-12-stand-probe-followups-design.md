# Stand Short-Probe Follow-ups — Design

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

Date: 2026-07-12. Closes the four blocking follow-ups on
`docs/run-ledger.md` for run `stand_short_probe_idle_loop_v1`, then Phase B
tooling. Companion to `2026-07-12-post-training-quality-gate-design.md` (OQs
resolved here). Investigation/implementation design — not a run-ledger row.

## Purpose

1. **Close the incomplete run** with deterministic MimicEvaluator metrics +
   policy visual (human eyeball), then update the ledger verdict.
2. **Fix the launcher** so `SHORT_PROBE_EPOCHS` matches resolved `num_steps`.
3. **Build the post-training training-quality gate** (TensorBoard parse path).
4. **Record rule misalignments** found while grounding this work in the
   verified ProtoMotions logging surface (`d85bc21`).

## Decisions (locked)

| Item | Choice |
|---|---|
| Session scope | **B** — close run (eval + visual) first, then tooling |
| Deterministic eval | Thin wrapper over ProtoMotions `inference_agent.py --full-eval` → `MimicEvaluator.evaluate()` |
| Visual | Policy rollout on Genesis (mean action) → MuJoCo oracle front+side |
| Execute in session | Build + run on GPU + update ledger |
| Metric persistence (gate v1) | **Parse TensorBoard** under `lightning_logs/` — no JSONL callback |
| `kl_max_per_dim` | Drop from v1 gate checks (not logged by vendored PPO) |
| Short-probe gate | Advisory; full-run gate later is hard |
| Baseline | Establish-baseline mode for run #1 (absolute + slope); pin artifact only on accept |

## Non-goals

- JSONL Fabric logger; vendor edits under `third_party/ProtoMotions/`
- Reward / tracking-coef changes; re-running the probe to 150 epochs in this cycle
- Automated visual classifier

---

## Phase A — Close `stand_short_probe_idle_loop_v1`

### A.1 Deterministic eval — `tools/eval/eval_checkpoint.py`

**Mechanism:** Same path as stock `inference_agent.py --full-eval`: load
`resolved_configs_inference.pt` beside the checkpoint, build env+agent on
**Genesis**, `agent.load(ckpt, load_training_state=False)`, then
`agent.evaluator.evaluate()` (mean action).

**CLI:** `--checkpoint` (required); `--out` (default
`runs/eval/<run_id>/deterministic_eval.json`); `--simulator genesis` (asserted);
`--num-envs` optional; `--motion-file` optional (default from frozen configs —
this run: `runs/stand_probe/idle_loop_v1/stand_motion.pt`).

**Output JSON:** full `evaluation_log` + `num_eval_items` + `evaluated_score` +
metadata (`checkpoint`, `simulator`, `gate_profile`). Phase A records numbers;
formal TB gate is Phase B. Still *compare* `eval/gt_error/mean` to
`stand_readiness_v1.tracking_offbaseline_gt_error_max` as an absolute advisory
bound (no baseline yet).

**Shared library:** `knockout/eval/checkpoint_eval.py` — load+evaluate helper
importable without scraping stdout (unit-testable JSON writer).

### A.2 Policy visual — `tools/eval/render_policy.py`

**Mechanism:** Same load helper. Finite-horizon deterministic rollout; after
each step record COMMON-API state:

- `root_pos`, `root_rot` (xyzw) from `get_root_state()`
- `dof_pos` from `get_dof_state()`

Feed into existing `knockout.eval.render.render_front_and_side`. Run
`round_trip_matches_genesis` once before writing videos.

**CLI:** `--checkpoint`, `--out-dir` (default `runs/eval/<run_id>/visual/`);
`--max-steps` default `min(clip_length, evaluator.max_eval_steps)` (resolved:
`max_eval_steps=600`); `--num-envs 1`; Genesis asserted; headless.

**Artifacts:** `front.mp4`, `side.mp4`, `visual_meta.json`. Human verdict in
ledger (upright idle, no bird-leg/mirror, feet plant).

### A.3 Ledger update

After both tools succeed: fill Key result with `eval/gt_error/mean`,
`eval/success_rate`, visual paths + human verdict; set Verdict
PASS/FAIL/INCOMPLETE (INCOMPLETE only on tool crash); clear follow-ups 1–2.

---

## Phase B — Tooling

### B.1 Launcher fix — `tools/train/launch_stand_short_probe.py`

**Root cause:** CLI default `--num-steps 24` computed `training_max_steps`, but
resolved PPO used `num_steps=32` with no override →
`3686400 // 1024 // 32 = 112` epochs.

**Fix:** Pass both overrides:
`agent.training_max_steps=…` and `agent.num_steps=…` (same CLI value). Default
`--num-steps` to **32** (match plain-Mimic `mlp.py`). Post-resolve assert both
`num_steps` and derived epochs against `resolved_configs.pt`. Update
`tests/train/test_launch_short_probe.py`.

### B.2 Training-quality gate — TB parse

Library `knockout/eval/training_quality.py`; CLI
`tools/eval/check_training_quality.py`.

**Open questions from `2026-07-12-post-training-quality-gate-design.md` — resolved:**

| OQ | Decision |
|---|---|
| 1 Persistence | Parse TensorBoard event files under the run’s `lightning_logs/` |
| 2 Baseline | Establish-baseline mode for run #1; write `runs/eval/baselines/<gate_version>.json` only on accept |
| 3 `kl_max_per_dim` | Drop from v1 checks; profile field may remain unused |
| 4 Short probe | Advisory (non-zero exit only on crash/parse failure) |
| 5 Thresholds | Re-check EV / `actor/std_mean` against this run’s TB after Phase A; do not invent new coefs |

**Inputs:** run-dir TB + optional `deterministic_eval.json` (required when TB
lacks `eval/*` — this probe’s case: `eval_metrics_every=200`, run &lt; 200).

**Verified keys (gate reads these exact strings):**

| Concern | Logged key |
|---|---|
| Critic | `critic/explained_variance` |
| Tracking (eval epochs / post-hoc) | `eval/gt_error/mean`, `eval/success_rate` |
| Action std | `actor/std_mean` (already logged — not derived) |
| KL (mean only) | `actor/approx_kl` / `actor/kl` |
| Episode length (health only) | `info/episode_length` |

**Output:** `runs/eval/<run_id>/training_quality.json` (`SuiteResult`-style).

Also reconcile `knockout/protomotions_ext/ppo_diagnostics.py`: mark
`actor/std_mean` as vendored-present; stop listing `action_std` /
`kl_max_per_dim` as if they were logged. Update `eval-gates-catalog.md` when
the gate ships.

---

## Errors, tests, layout

**Fail closed:** missing ckpt / `resolved_configs_inference.pt`; simulator ≠
Genesis; round-trip fail before render; TB missing required tags (EV) — but
missing in-run `eval/*` allowed when `deterministic_eval.json` is supplied.

**Tests (CPU):** JSON writer; TB parser + gate compare on fixture scalars;
launcher override list includes `agent.num_steps`; pose-record shape helper
with fake tensors.

**Layout:**

- `knockout/eval/checkpoint_eval.py` — shared load + evaluate + pose rollout
- `knockout/eval/training_quality.py` — TB parse + profile compare
- `tools/eval/eval_checkpoint.py`, `render_policy.py`, `check_training_quality.py`
- Fix `tools/train/launch_stand_short_probe.py` (+ tests)

---

## Post-run-analysis rule audit (Cursor + Claude)

Audited `.cursor/rules/post-run-analysis.mdc` and
`.claude/rules/post-run-analysis.md` (bodies identical aside from Cursor YAML
frontmatter). Compared to verified ProtoMotions `@ d85bc21` logging, gate
profile, retired Stage-1 probes, and this run’s artifacts.

### Misalignments (fix both copies together)

| # | Rule says | Verified reality | Fix |
|---|---|---|---|
| 1 | Informal names: `explained_variance`, `action_std`, `ep_len` | Exact TB keys: `critic/explained_variance`, `actor/std_mean`, `info/episode_length`. Primary Mimic tracking key: `eval/gt_error/mean` | Name the exact keys in §1; keep “confirm keys” only for AMP/ASE variants |
| 2 | Critic healthy at EV ≥ **~0.85** | Analysis band is fine, but `GateProfile.explained_variance_min=0.30` is the gate floor and still underived. Agents conflate “healthy” with “gate pass” | Split: analysis healthy band (~0.85) vs profile floor (cite `gate_profiles.py`); do not hard-block proposals on 0.85 alone |
| 3 | Read **per-dim (max) KL**; failure mode `kl_max_dim blowup` | Vendored PPO logs **mean KL only** (`actor/kl`, `actor/approx_kl`). No per-dim KL anywhere. Violates the rule’s own “metric that cannot prove itself does not drive a decision” | Mark per-dim KL as **unavailable on this stack**; demote the failure-mode row to “requires instrumentation”; use mean KL as weak proxy only, labeled as such |
| 4 | Optimizer bullet: `action_std` (σ-creep) | Logged as **`actor/std_mean`**. `ppo_diagnostics.py` incorrectly lists `action_std` / `kl_max_per_dim` under “derived here” as if the training loop emitted them | Cite `actor/std_mean`; fix diagnostics module in Phase B |
| 5 | “Termination distribution — contact / height / timeout” | Not verified as a first-class TB series in the plain-Mimic path used here; may be absent or named differently | Require confirming logged termination keys before using them; if absent, say so and do not invent a split |
| 6 | “Never lifts off baseline → … before the **probe suite**” | Stage-1 zero-action **probe suite retired 2026-07-12** (audit). Universal backstop is post-training tracking + visual | Replace “probe suite” with “pre-training faithfulness gates + post-training tracking/visual” |
| 7 | Silent on where metrics live | No `metrics.jsonl`. Fabric → **TensorBoard** (and/or wandb). `eval/*` only on eval epochs (`eval_metrics_every`; this run: 200, so **no in-run eval** under 200 epochs) | Add: read TB under `lightning_logs/`; if `eval/*` missing, run post-hoc `MimicEvaluator` (`eval_checkpoint`) before judging tracking |
| 8 | Mimic “per-body tracking error” as reward-component read | Training logs scaled reward means (e.g. `env/scaled_r/gt_rew_mean`); body-wise errors are primarily under `eval/*` on eval cadence | Prefer `eval/gt_error|gr_error|max_joint_error` for tracking anatomy; treat scaled_r as reward-share, not body error |

### Still correct (keep)

- `ep_len` / survival ≠ objective; charts + video both required; deterministic = deployable gate; resume ignores `--overrides`; three ranked proposals + pre-proposal exploitable-optimum gate; leverage hierarchy; no reward hand-tuning via this rule’s proposals (that lives in CLAUDE.md).

### Sync requirement

Any edit must land in **both** `.cursor/rules/post-run-analysis.mdc` and
`.claude/rules/post-run-analysis.md` in the same change (CLAUDE.md: keep in
sync). Prefer applying the table above as a dedicated docs/rules task in the
implementation plan (after Phase A metrics exist, so key names stay cited from
evidence).

---

## Implementation order

1. Shared `checkpoint_eval` helper + `eval_checkpoint` CLI + CPU tests
2. Run deterministic eval on `runs/stand_short_probe_idle_loop_v1/last.ckpt`
3. `render_policy` CLI + run visual; human verdict
4. Update `docs/run-ledger.md`
5. Launcher `num_steps` fix + tests
6. TB training-quality gate + `ppo_diagnostics` reconcile + catalog
7. Patch both post-run-analysis rule copies per audit table

## Exit criteria

- Ledger row no longer INCOMPLETE for lack of det-eval/visual (PASS or FAIL with cited metrics + video paths)
- Next short probe would complete exactly `SHORT_PROBE_EPOCHS` under the fixed launcher
- `check_training_quality` produces a JSON result for this run (advisory)
- Both post-run-analysis rule copies cite exact ProtoMotions keys and no longer require unlogged per-dim KL
