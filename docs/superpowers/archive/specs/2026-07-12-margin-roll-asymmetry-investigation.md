# Margin Roll Asymmetry Investigation

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

Date: 2026-07-12. Investigation only — **not** a training-run ledger row. Follows the ambiguous directional read on `stand_short_probe_idle_loop_v2` margin eval (`docs/superpowers/specs/2026-07-12-stand-probe-margin-eval-design.md`).

Artifacts: `runs/eval/stand_short_probe_idle_loop_v2/margin/asymmetry_probe/` (probe CLI: `tools/eval/investigate_margin_asymmetry.py`).

## Question

Is `roll_+*` failing while `roll_-5` recovering a **real left/right policy limit**, or an **evaluation / coordinate-frame artifact**? Path B (train-with-kick) and Phase 2 stand exit stay blocked until this is settled.

## Method

1. Re-read kick implementation (`knockout/eval/margin_eval.py`): `new_rot = quat_mul(kick, root_rot)` with kick axis fixed **world** `X=[1,0,0]` (named roll) / `Y=[0,1,0]` (named pitch), COMMON xyzw.
2. Measure clean-reset projected gravity and stance geometry on Genesis.
3. Compare `|pg|` after ±roll for **world-left** (current) vs **body-right** composition.
4. Mean-action rollouts for mirrored pairs under the same reset path.
5. Render front/side for `roll_+5`, `roll_-5`, `roll_+10`, `roll_-10`.

## Findings (evidence)

### 1. Roll-sign / reference frame — **artifact confirmed**

Clean reset after motion spawn is **not upright**:

| Quantity | Value |
|---|---|
| `pg` (body) | `(0.028, 0.289, -0.957)` |
| `\|pg\|_horizontal` | **0.291** |
| Corrected lean (X-forward, Y-left) | pitch **≈1.7°**, roll **≈16.8°** |

Named `roll` kicks about **fixed world X** modulate that existing **roll** lean (`pg_y`); they do **not** produce mirrored ± perturbations:

| Condition | roll lean after kick | \|pg\| | Policy proxy (200 steps) |
|---|---|---|---|
| clean | ≈16.8° | 0.291 | (baseline holds) |
| `roll_+5` | ≈21.8° | **0.373** | topple (`h≈0.15`, `pg≈1`) |
| `roll_-5` | ≈11.8° | **0.207** | **holds** (`h≈0.93`, `pg≈0.15`) |
| `roll_+10` | ≈26.8° | 0.452 | topple |
| `roll_-10` | ≈6.8° | 0.122 | topple (later) |
| `roll_-15` | ≈1.8° | **0.040** | nearly upright at kick, still fails later |

`|pg(+)|` vs `|pg(-)|` differ by **0.17 / 0.33 / 0.49** at 5°/10°/15° — far outside any noise band. Negative world-roll **cancels** the clip’s native ≈17° roll; positive world-roll **adds** to it. That fully explains the margin report’s `roll_-5` success vs `roll_+5` failure without invoking a policy left/right bias.

Body-right composition (`quat_mul(root, kick)`) **flips the sign** of which amplitude increases lean but preserves the same `|pg|` asymmetry — so the bug is “±degrees on a leaned spawn,” not merely left- vs right-multiply.

Convention check: kick uses COMMON xyzw + `StateConversion.COMMON` (correct per genesis-protomotions practices). Axis labels match aerospace X=roll / Y=pitch **in world**. The failure mode is applying world-fixed ±angles on a **non-upright** clip root, not a wxyz/xyzw swap.

### 2. Initial contact / CoM / L–R stance

At the reset instant (before a physics step):

- Foot contact force norms are **all 0** (contacts not yet populated) — not informative for weight bias.
- Unweighted body-mean CoM vs stance midpoint: offset `≈(0.02, -0.06) m` (small).
- Root vs stance midpoint: `≈(-0.03, 0.02) m` (small).
- Left vs right foot mean XY differ mainly along world X (≈0.74 m) with ≈0.04 m in Y; with body X ≈ −world X this reads as a **staggered** (fore–aft) foot placement more than a large lateral load bias.
- Front-view frames at t≈0 for ±5 look approximately upright/symmetric; they do **not** show an obvious one-legged plant that would alone explain the metric gap.

Stance geometry does **not** look like the primary driver of the ±5 metric cliff; the kick lean asymmetry does.

### 3. Mirrored videos (same mean-action path)

Under `runs/eval/.../margin/asymmetry_probe/visual_world_left/`:

- `roll_+5` / `roll_+10`: late front/side frames show **full topple** (horizontal / on-side).
- `roll_-5`: late front/side frames show **continued upright idle**.

This matches the numeric proxy and the original margin_report (`roll_+5` gt_error 1.25 / success 0 vs `roll_-5` 0.054 / success 1).

### 4. What is still a real policy signal

Even after correcting the frame story:

- `roll_-10` starts **closer to upright** (`|pg|=0.12`) than clean, yet still fails in the original margin eval (gt_error 1.50) and in the probe topple proxy — so recovery is **not** uniformly robust once dynamics leave the clean-spawn basin.
- Pitch schedule in the original report is comparatively fair (`|pg|` after ±5 ≈ 0.30 / 0.31) and shows graceful degradation until `pitch_-15`.

So: clean-spawn tracking remains real; **robust multi-direction recovery is still unproven** — but the **signed roll asymmetry in the v1 margin report is not a trustworthy left/right policy diagnosis**.

## Verdict

| Claim | Status |
|---|---|
| Asymmetry is a real L/R policy limitation | **Not confirmed** — primarily eval artifact |
| Path B (train-with-kick) | **Do not trigger** on this evidence |
| Phase 2 stand exit | **Still unclaimed** |

## Next (eval fix before any retrain)

Re-run margin only after kicks are **equal-magnitude leans**, e.g.:

1. Strip root to yaw-only (heading), then apply ±roll / ±pitch about body axes from that upright-heading frame; or
2. Target `lean = lean0 ± δ` with `|Δpg|` matched across signs.

Then compare mirrored pairs again. Only if equal-|pg| ±roll still splits hard should Path B be reconsidered. Until then, treat the existing roll± table as **invalid for directional conclusions**.
