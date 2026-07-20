# Stand Probe Margin Eval — Design

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

Date: 2026-07-12. Next step after post-run analysis of
`stand_short_probe_idle_loop_v2` (`docs/run-ledger.md`). Investigation /
eval-tooling design — **not** a training-run ledger row unless the train
fallback fires.

Companion context: Phase 1 exit explicitly does **not** equal PRD Phase 2
stand exit (`2026-07-11-phase1-foundation-and-stand-readiness-design.md` —
Phase 2 requires Mimic idle tracking from **perturbed init**). Clean-spawn
det eval on v2 already PASSes (`eval/gt_error/mean` 0.057 m, success 1.0,
upright visual).

## Purpose

1. **Primary (Proposal 1):** Measure **recovery margin** of
   `runs/stand_short_probe_idle_loop_v2/last.ckpt` under fixed
   **root-orientation** kicks — report clean vs perturbed metrics + visual.
2. **Train fallback (still Proposal 1 path B):** Only if the margin report
   shows clear collapse under the smallest kick, run a short probe with the
   same root-init kicks in training (separate ledger row).
3. **Document fall backs** (Proposals 2 and 3 from post-run analysis) — not
   built in this cycle; tripwires only.

## Decisions (locked)

| Item | Choice |
|---|---|
| Cycle shape | **C** — eval-only margin probe first; train only if margin is clearly red |
| Pass criteria (this cycle) | **C** — **report only**; no hard PASS/FAIL margin gate. Still print distance to clean-spawn `stand_readiness_v1` line (`tracking_offbaseline_gt_error_max` = 0.45 m) as a compare-to, not a tripwire |
| Perturbation v1 | **A** — root orientation only (pitch and roll separately, fixed amplitudes) |
| Approach | Thin CLI/library on top of existing `knockout.eval.checkpoint_eval` load path — do **not** fork MimicEvaluator internals or edit `third_party/ProtoMotions/` |
| Backend | Genesis asserted (same as `eval_checkpoint` / `render_policy`) |
| Checkpoint | Default `runs/stand_short_probe_idle_loop_v2/last.ckpt`; motion file from frozen inference configs (idle_loop stand MotionLib) |
| Visual | Optional; at least worst-case perturbed condition → front+side via existing render path |
| Reward / recipe | Unchanged — no coef/weight retunes |

## Non-goals

- Hard margin gate thresholds this cycle (need first-report data first)
- DOF noise, XY push, or start-frame randomization in v1 (escalate only if root-kick report is trivially green)
- Phase 2 full stand campaign / multi-clip training
- Proposal 2 (EV gate conditioned on `return_std`) implementation
- Proposal 3 (second stand-membership clip) training run
- Vendor edits under `third_party/ProtoMotions/`
- Automated visual classifier

---

## Grounding (v2 post-run — do not re-litigate)

- **LOCAL** approach validated: in-run `eval/gt_error/mean` 1.29 → 0.057 with
  success 0% → 100% from eval epoch 200; det eval confirms; visual upright idle.
- vs v1: under-trained probe (112 epochs), not recipe/rig/clip corruption.
- Advisory EV FAIL (final −0.75) coincides with `critic/return_std` collapsing
  ~1.1 → ~0.015 after tracking terminations → 0; `critic/value_mean` tracks
  `critic/return_mean` — EV is largely uninformative once the clip is solved,
  not evidence of critic death destroying tracking.
- Exploitable optimum (plain Mimic): sole termination `tracking_error` when max
  body-pos error > 0.5 m; dense gt/gr/gv/gav/rh exp-MSE. Clean-spawn idle
  optimum is already found; margin testing changes the **init distribution**
  the policy must recover from.

---

## Primary — margin eval (Proposal 1 path A)

### Mechanism

1. Load agent+env via `load_inference_agent` (Genesis, headless).
2. Run **clean** deterministic baseline (reuse `run_full_eval` or equivalent
   mean-action rollout metrics) — expect agreement with existing
   `deterministic_eval.json` within normal noise.
3. For each named root-orientation condition:
   - Reset to the clip’s nominal start (same as clean eval).
   - Apply a **root rotation kick** about pitch **or** roll (not both) at a
     fixed amplitude from a versioned schedule.
   - Write COMMON-API root state (xyzw) after the kick; assert quaternion
     conventions at the env boundary (no raw qpos wxyz bypass).
   - Roll out mean action for a fixed horizon (default:
     `min(clip_length, evaluator.max_eval_steps)` — same as `render_policy`).
   - Record: `eval/gt_error/{mean,max,min}`, `eval/success_rate`, early
     termination / episode length proxy, kick metadata (axis, amplitude_deg,
     projected-gravity before/after kick).
4. Optionally render front+side for the **worst** perturbed condition by
   `gt_error/mean` (and clean for side-by-side if cheap).

Exact kick amplitudes (degrees) are **named constants** locked in the
implementation plan after a cheap zero-action tip calibration on soma23
Genesis (amplitudes that produce a visible lean but are not instant
unrecoverable topples under PD). Do **not** invent a success threshold from
those amplitudes — this cycle only reports.

### CLI / layout

- Library: `knockout/eval/margin_eval.py` (schedule + kick + report writer;
  importable without scraping stdout).
- CLI: `tools/eval/eval_margin.py`
  - `--checkpoint` (required or default to v2 `last.ckpt`)
  - `--out-dir` default `runs/eval/<run_id>/margin/`
  - `--simulator genesis` (asserted)
  - `--amplitudes-deg` optional override of schedule (for calibration only)
  - `--render-worst` flag for visual
- Artifacts:
  - `margin_report.json` — clean + per-condition metrics + compare-to 0.45 m
  - `visual/` optional (`front.mp4`, `side.mp4`, `visual_meta.json`)

### Report contents (minimum)

```json
{
  "checkpoint": "...",
  "simulator": "genesis",
  "gate_profile": "stand_readiness_v1",
  "compare_to_gt_error_m": 0.45,
  "clean": { "eval/gt_error/mean": 0.0, "eval/success_rate": 0.0 },
  "conditions": [
    {
      "name": "pitch_+A",
      "axis": "pitch",
      "amplitude_deg": 0.0,
      "metrics": {},
      "delta_gt_error_vs_clean": 0.0
    }
  ],
  "worst_condition": null,
  "human_notes": null
}
```

No `passed: true/false` field this cycle — human reads the report.

### Train fallback tripwire (Proposal 1 path B)

Fire a **new short-probe training run** (ledger row) only if the report shows
**clear collapse**, defined qualitatively for v1 as any of:

- Immediate tip / episode length near the clean-spawn failure floor under the
  **smallest** scheduled kick while clean remains healthy; or
- Perturbed `eval/gt_error/mean` remains near the v1 failure regime (~1 m) /
  success stays 0 across the schedule while clean stays ~0.057 / success 1.0.

If the report is ambiguous (moderate degradation, partial recovery), **do not**
auto-train — stop and decide with the numbers in hand (may tighten a numeric
tripwire then).

Train fallback (when fired): same plain Mimic recipe / same idle clip; add the
**same** root-orientation kick distribution at env reset; keep
`SHORT_PROBE_EPOCHS` / launcher discipline; no reward coef changes. Exact env
hook design is deferred to the implementation plan for path B (only authored
if path A trips).

---

## Fallbacks (documented only)

### Proposal 2 — Condition EV gate on `return_std`

**When:** Longer runs keep treating advisory EV FAIL as blocking noise after a
solved clip (`return_std` near floor, `value_mean`≈`return_mean`, tracking
PASS).

**Change:** In `knockout/eval/training_quality.py` / `GateProfile` — skip or
soften `explained_variance` when `critic/return_std` is below a named floor
**and** tracking already PASSes.

**Not in this cycle.**

### Proposal 3 — Second stand-membership clip

**When:** Margin report looks healthy (policy recovers from root kicks) but we
need distribution breadth before Phase 2 rather than more single-clip polish.

**Change:** New short probe on a second admitted stand-membership clip; same
plain Mimic `mlp.py` recipe; no reward retune.

**Not in this cycle.**

---

## Ledger policy

- Path A (margin eval) → update **Decisions** on the existing v2 row (pointer
  to this spec + artifact paths). **No new ledger row.**
- Path B (train fallback) → **new** ledger row when/if it runs.
- Proposals 2–3 → their own specs/plans when tripwired; not ledger rows until
  a training run exists.

---

## Errors / tests

- Fail closed: missing ckpt / `resolved_configs_inference.pt`; simulator ≠
  Genesis; kick applied via wrong quaternion convention; round-trip fail
  before any margin visual.
- CPU unit tests: schedule naming; report JSON shape; kick composition on a
  fake root quaternion (no Genesis).
- Genesis smoke: one clean + one kick condition on v2 ckpt writes
  `margin_report.json`.

---

## Exit criteria

1. Spec approved; implementation plan follows this document literally.
2. `eval_margin` produces `margin_report.json` for v2 on Genesis with clean +
   pitch/roll schedule.
3. Human read of the report decides: stop / tighten tripwire / fire path B /
   escalate to fallback 2 or 3.
4. Ledger v2 Decisions updated with post-run EV reinterpretation + pointer
   here (this branch).
5. Short-probe green still does **not** claim Phase 2 stand exit.

## Implementation order (sketch — plan will expand)

1. Zero-action tip calibration → lock amplitude constants.
2. `margin_eval` library + CPU tests.
3. `eval_margin` CLI + Genesis smoke on v2.
4. Optional worst-case visual.
5. Human report read → path B or stop; update ledger Decisions with artifact
   paths.
