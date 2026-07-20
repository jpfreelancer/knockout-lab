# Heading-Relative Margin Kick — Design

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

Date: 2026-07-13. Eval-tooling fix after
`docs/superpowers/specs/2026-07-12-margin-roll-asymmetry-investigation.md`.
**Not** a training-run ledger row unless Path B later fires (separate plan).

Companion: original margin design
`docs/superpowers/specs/2026-07-12-stand-probe-margin-eval-design.md` (path A
report-only cycle still applies; this doc **replaces** the kick construction
only).

## Purpose

1. Replace the world-fixed root kick so ±roll / ±pitch are **equal-magnitude
   leans** from an upright heading frame (fixes the v1 directional artifact).
2. Re-run report-only margin on `stand_short_probe_idle_loop_v2/last.ckpt`.
3. Human read of mirrored pairs; Path B / Phase 2 stand exit stay unclaimed
   unless the fair report clearly collapses under the smallest kick.

## Decisions (locked)

| Item | Choice |
|---|---|
| Kick construction | **Yaw-strip**, then ± body-axis roll (X) / pitch (Y) |
| World-fixed kick | **Removed** — heading-relative is the only path |
| Clean baseline | **Yaw-stripped upright** at clip heading (amplitude 0), not clip-native lean |
| Amplitudes | Keep **`(5, 10, 15)`°**; re-check zero-action calibration on yaw-stripped pose |
| Report path | Overwrite `runs/eval/.../margin/margin_report.json` (v1 directional table invalidated by investigation) |
| Path B / Phase 2 | Out of scope this cycle — human tripwire only after fair re-run |
| Backend | Genesis; COMMON xyzw `ResetState` (no raw wxyz bypass) |

## Non-goals

- Dual `--kick-frame` modes or keeping world-fixed for repro
- `lean0 ± δ` around clip-native lean
- Train-with-kick (Path B), EV-gate change, second clip
- Phase 2 stand-exit claim
- Reward / recipe changes
- Vendor edits under `third_party/ProtoMotions/`

## Grounding (do not re-litigate)

- Clip clean spawn has ≈16.8° roll lean (`|pg|≈0.29`). World-fixed
  `quat_mul(kick_about_X, root)` made `roll_+5` add lean and `roll_-5` cancel
  it — v1 signed-roll table is **invalid for L/R policy conclusions**.
- Stance CoM/root offsets were small; artifact is kick frame, not plant bias.
- Clean-spawn tracking (det eval ≈0.057 m) remains real; multi-direction
  recovery is still unproven under a **fair** schedule.

## Mechanism

After each MimicEvaluator / margin reset (clip nominal root + dof):

1. Read COMMON `root_rot` (xyzw), `root_pos`, `dof_pos`.
2. Build **yaw-only** quaternion: extract yaw about world Z; set
   `yaw_rot = quat_from_angle_axis(yaw, [0,0,1], w_last=True)`.
   (Reuse the same yaw extraction idea as
   `knockout/eval/checks/clip_topology._extract_yaw` — promote a shared
   helper under `margin_eval` or a tiny rotations util in `knockout/eval/`
   if needed; do not redefine a second formula elsewhere.)
3. **Clean (amp 0):** `new_rot = yaw_rot`.
4. **Kicked:** `kick = quat_from_angle_axis(±amp, body_axis)` with body axis
   `X=[1,0,0]` (roll) or `Y=[0,1,0]` (pitch); compose
   `new_rot = quat_mul(yaw_rot, kick, w_last=True)` (body-right in the
   yaw-stripped frame).
5. `ResetState` with `new_rot`, same `root_pos` / `dof_pos`, zero root and dof
   velocities, `StateConversion.COMMON`.
6. Record `pg_horizontal_after_kick` (and optionally per-axis lean) in the
   condition row.

**Symmetry invariant (must hold):** for any amplitude, after applying the
heading kick from a **leaned** synthetic root, `|pg(+)|` and `|pg(-)|` agree
within a tight CPU-test tolerance (plan target: abs diff &lt; 0.05). Same for
pitch.

**Clean vs det-eval:** heading-clean is **not** numerically the same spawn as
`deterministic_eval.json`. Report metadata must set
`kick_frame: "heading_yaw_strip"` and note that clean is yaw-stripped.

## CLI / layout

| Path | Change |
|---|---|
| `knockout/eval/margin_eval.py` | Replace world-left kick with yaw-strip + body-right; clean path uses amp-0 heading strip; report metadata |
| `tools/eval/calibrate_root_kick.py` | Calibrate on yaw-stripped upright (not identity-from-default alone if that differs — match margin spawn path as closely as practical) |
| `tools/eval/eval_margin.py` | Unchanged UX; behavior follows library |
| `tests/eval/test_margin_eval.py` | Add symmetry tests from leaned spawn; update any world-left assumptions |
| `docs/eval-gates-catalog.md` | Note heading-relative kick / supersedes world-fixed |
| `docs/run-ledger.md` | After re-run: update v2 Decisions with fair margin numbers + Path B stay/no |

Artifacts stay under `runs/eval/stand_short_probe_idle_loop_v2/margin/`.
Investigation artifacts under `margin/asymmetry_probe/` remain the audit trail
for why v1 roll± was invalid.

## Calibration

Re-run `calibrate_root_kick` with the **same** yaw-strip + body kick as margin
eval. Accept rule unchanged: `ok_visible` (pg₀ ≥ 0.05) and `ok_not_instant`
(tip not in first 2 steps) for each of {5,10,15}° on pitch and roll. If 15°
fails (b), drop it and document; if 5° fails (a), escalate — do not silently
keep a dead schedule.

## Human read / Path B tripwire

Report-only. After Genesis re-run:

- Confirm `|pg|` symmetry on mirrored pairs in the JSON.
- Compare tracking / success across ±roll and ±pitch.
- **Path B** only if the **smallest** fair kick (±5°) clearly collapses
  recovery (both signs or the weaker sign still far above the 0.45 m
  compare line with success 0) — write a **new** plan; do not auto-train.
- Phase 2 stand exit remains **unclaimed** until recovery is robust across
  directions under this fair schedule.

## Success criteria

1. CPU: ±roll and ±pitch from a leaned root yield `|pg(+)| ≈ |pg(-)|`
   (within plan tolerance).
2. Genesis: calibration passes for locked amplitudes on heading frame.
3. New `margin_report.json` has `kick_frame: "heading_yaw_strip"`; clean is
   heading-upright; mirrored roll pairs are interpretable as real margin.
4. Ledger updated; Path B / Phase 2 not claimed without human tripwire.

## Risks

- Yaw extraction formula mismatch with ProtoMotions heading elsewhere →
  mitigate by one shared helper and a large-yaw unit check.
- Heading-clean may degrade vs clip-lean det eval if the policy overfit the
  leaned spawn — that is a **real** finding to report, not a reason to restore
  world-fixed kicks.
- Overwriting `margin_report.json` loses easy side-by-side with v1 — mitigated
  by investigation doc + git history / asymmetry_probe artifacts.
