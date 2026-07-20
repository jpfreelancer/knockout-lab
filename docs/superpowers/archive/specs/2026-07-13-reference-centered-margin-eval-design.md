# Reference-centered margin eval — design

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

Date: 2026-07-13
Status: design locked (separate from, and sequenced before, any training-distribution spec)
Supersedes: the heading-yaw-strip kick mode (`KICK_FRAME = "heading_yaw_strip"`) in
`docs/superpowers/specs/2026-07-13-heading-relative-margin-kick-design.md`.

## Why

The `stand_short_probe_idle_loop_v2` clip spawns leaned (≈16.8° roll, confirmed present
in the MotionLib source, not a reset artifact). Two prior margin-eval frames were both
unfair for a *leaned* reference:

1. **v1 world-fixed kicks** — ±δ about world axes on a leaned spawn gave unequal lean
   magnitudes per sign → directional asymmetry was an evaluation artifact.
2. **v2 heading-yaw-strip + upright clean baseline** — the "clean" baseline yaw-strips to
   an *upright* pose, which is **off-reference** for this clip. The policy fails from that
   upright baseline (1.22 m gt_error, 0 success) but recovers when a negative-roll kick
   nudges it back toward the clip's native lean. So v2's clean baseline measures the wrong
   center.

The recovery question we actually want to answer: **starting from the clip's own
reference pose, how far can the policy be displaced (symmetrically, per body axis) and
still return to the reference?**

## Decisions (locked)

- **Kick construction:** perturb ±δ about the **reference pose** on **body axes**:
  `new_rot = quat_mul(ref_root_rot, kick(axis, ±δ))`.
  `ref_root_rot` is the env's actual post-reset spawn orientation (the per-env clip
  reference — single source of truth, no baked constant).
- **Fairness invariant (this is the crux):** the controlled variable is **geodesic
  displacement from the reference**, not `|pg|`. Conjugation preserves rotation angle, so
  `geodesic_angle(quat_mul(ref, kick(±δ)), ref) = |δ|` for **both signs and any
  reference**. `|pg|` will differ between +δ and −δ on a leaned reference — that is
  expected and reported as info only, no longer an assertion.
- **Clean baseline:** δ=0 ⇒ identity kick ⇒ the reference pose itself. Must reproduce the
  deterministic-eval gt_error (≈0.057) — this is the built-in sanity check that the center
  is right.
- **Amplitudes:** reuse 5° / 10° / 15° (comparable to prior runs).
- **Axes:** both roll (bodyX) and pitch (bodyY), ± each → full basin picture.
- **Disposition of v2:** replace the heading-yaw-strip mode. The upright-heading baseline
  is off-reference for a leaned clip and not meaningful; no need to keep it selectable.
- **`KICK_FRAME`:** `"reference_body"`.
- **Gating:** this is an eval-only gate (no ledger row, no training). Its read scopes the
  *separate, later* training-distribution spec — it does not commit to training.

## What changes in code

- `knockout/eval/margin_eval.py`
  - Replace `compose_heading_root_rot` with a reference-centered composer
    (`quat_mul(ref_root_rot, kick)`; amp 0 → return `ref_root_rot` unchanged).
  - `KICK_FRAME = "reference_body"`; clean condition renamed (`clean_reference`, δ=0).
  - Drop the `PG_SYMMETRY_TOL` `|pg|`-symmetry assertion; keep `pg_horizontal_after_kick`
    as reported info.
- `tools/eval/calibrate_root_kick.py`
  - Zero-action tip calibration now starts from the **clip reference pose** and applies
    reference-body ±δ kicks (not a yawed-upright start). Confirm 5/10/15° each remain
    `ok_visible` + `ok_not_instant`.
- `knockout/eval/heading.py` — unchanged; still used by `clip_topology.py`. Keep.
- Tests
  - `tests/eval/test_margin_eval.py`: replace the `|pg|`-symmetry test with a
    **geodesic-symmetry** test (geodesic-to-reference = |δ| for both signs from a leaned
    reference, for roll and pitch). Update `kick_frame` metadata assertion.
  - Add a CPU test that δ=0 returns the reference orientation bit-for-bit.

## Exit criteria (for the eval, not for training)

1. Unit tests pass (geodesic symmetry, δ=0 identity, metadata).
2. Genesis zero-action calibration: 5/10/15° reference-body kicks all visible + not
   instant-fall.
3. Genesis margin re-run produces: clean (δ=0) gt_error ≈ det-eval (≈0.057), and a
   per-axis ± recovery table centered on the reference.
4. Human read + ledger-adjacent note (spec doc, not a run-ledger row) interpreting the
   basin: is recovery symmetric about the reference in geodesic terms, and how wide.

## Result (2026-07-13)

Genesis margin re-run on `stand_short_probe_idle_loop_v2` (`kick_frame: reference_body`).
All exit criteria met.

**Center-is-right check:** clean (δ=0) `gt_error` **0.058 m**, success **1.0**,
`pg_horizontal` **0.291** — reproduces deterministic eval (0.057 m). The prior v2
heading-clean failure (1.22 m) was an off-reference baseline artifact, not a policy defect.

**Recovery basin (geodesic-centered, per-axis ±δ):**

| Condition | gt_error (m) | success | delta vs clean |
|---|---|---|---|
| clean (δ=0) | 0.058 | 1.0 | — |
| pitch_+5 | 0.097 | 1.0 | +0.039 |
| pitch_-5 | 0.070 | 1.0 | +0.013 |
| pitch_+10 | 0.150 | 1.0 | +0.093 |
| pitch_-10 | 0.106 | 1.0 | +0.048 |
| pitch_+15 | 1.076 | 0.0 | +1.018 |
| pitch_-15 | 0.158 | 1.0 | +0.100 |
| roll_+5 | 0.054 | 1.0 | −0.004 |
| roll_-5 | 1.248 | 0.0 | +1.190 |
| roll_+10 | 1.501 | 0.0 | +1.443 |
| roll_-10 | 1.212 | 0.0 | +1.155 |
| roll_+15 | 1.368 | 0.0 | +1.310 |
| roll_-15 | 1.148 | 0.0 | +1.090 |

**Basin summary:** Recovery is **not symmetric** about the reference despite equal
geodesic kicks. Pitch tolerates ±10° on both signs; **pitch_+15** breaks (success 0) while
**pitch_-15** still recovers. Roll is far narrower: only **roll_+5** recovers (gt ≈ clean);
**roll_-5** and all ±10°/±15° roll fail. Worst condition: **roll_+10** (gt 1.50 m).

**Interpretation:** The policy tracks the clip's native leaned reference well but has a
**narrow, sign-asymmetric recovery basin** — especially roll-negative and roll-large
displacements. This scopes the separate training-distribution spec: broadened init around
the reference pose (not upright-heading inits). No training fired from this eval.
Phase 2 stand exit: **still unclaimed**.

Artifact: `runs/eval/stand_short_probe_idle_loop_v2/margin/margin_report.json`
