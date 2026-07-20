# Reference-Centered Margin Eval Implementation Plan

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the heading-yaw-strip margin kick with a reference-centered kick — perturb ±δ on body axes about the clip's own spawn pose — so the fairness invariant is geodesic-displacement-from-reference (equal for ±δ) and the clean baseline (δ=0) reproduces the deterministic-eval gt_error, then recalibrate, re-run report-only margin on `idle_loop_v2`, and stop for a human read.

**Architecture:** Swap `compose_heading_root_rot` (yaw-strip + body kick) for `compose_reference_root_kick` (`quat_mul(ref_root_rot, kick(±δ))`); the composer's first arg is the env's actual post-reset spawn orientation (per-env clip reference — single source of truth). δ=0 returns the reference unchanged. Drop the `|pg|`-symmetry assertion (invalid for a leaned reference); assert geodesic symmetry instead. Recalibrate on Genesis from the clip reference pose; overwrite `margin_report.json` with `kick_frame: "reference_body"`. No train, no vendor edits.

**Tech Stack:** ProtoMotions `@ d85bc21`, Genesis, PyTorch, `protomotions.utils.rotations` (`quat_from_angle_axis`, `quat_mul`, `quat_rotate_inverse`, `w_last=True`), pytest. Venv: `source .venv_wsl/bin/activate`. GPU: `LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH`. Headless: `PYOPENGL_PLATFORM=osmesa` / `MUJOCO_GL=osmesa`.

**Spec:** `docs/superpowers/specs/2026-07-13-reference-centered-margin-eval-design.md`

**Prior art:** `docs/superpowers/specs/2026-07-13-heading-relative-margin-kick-design.md` (v2 heading-strip, superseded); `docs/superpowers/specs/2026-07-12-margin-roll-asymmetry-investigation.md` (why v1 world-fixed roll± is invalid); `knockout/eval/margin_eval.py`; `tests/eval/test_margin_eval.py`.

---

## File structure

| Path | Responsibility |
|---|---|
| `knockout/eval/margin_eval.py` | Reference-centered kick composer; `KICK_FRAME="reference_body"`; drop `PG_SYMMETRY_TOL` |
| `tools/eval/eval_margin.py` | Passes `kick_frame=KICK_FRAME` (value now `reference_body` — no code change, re-verify) |
| `tools/eval/calibrate_root_kick.py` | Calibrate from the clip reference pose using the reference-centered kick |
| `tests/eval/test_margin_eval.py` | Geodesic-symmetry from leaned reference; δ=0 identity; report metadata |
| `knockout/eval/heading.py` | **Unchanged** — still used by `clip_topology.py` (do not delete) |
| `docs/eval-gates-catalog.md` | Reference-centered note; supersede heading-strip row |
| `docs/run-ledger.md` | Reference-centered margin Decisions after Task 4–5 |

**Out of scope:** any training-distribution change (separate, later spec); Path B train; Phase 2 stand-exit claim; reward changes; keeping the heading-strip mode selectable.

**Locked constants (re-confirm amplitudes in Task 2):**

```python
MARGIN_ROOT_KICK_DEG: tuple[float, ...] = (5.0, 10.0, 15.0)
MARGIN_AXES: tuple[str, ...] = ("pitch", "roll")
KICK_FRAME = "reference_body"
```

---

### Task 1: Reference-centered composer + geodesic tests (TDD)

**Files:**
- Modify: `knockout/eval/margin_eval.py`
- Modify: `tests/eval/test_margin_eval.py`
- Modify: `tools/eval/eval_margin.py` (import name unchanged; re-verify only)

- [ ] **Step 1: Rewrite the failing tests**

Replace the three `compose_heading_*` tests (currently `tests/eval/test_margin_eval.py:37-78`) and update the import block. Full new content for those regions:

Update the import (`tests/eval/test_margin_eval.py:9-18`) — rename `compose_heading_root_rot` to `compose_reference_root_kick`:

```python
from knockout.eval.margin_eval import (
    KICK_FRAME,
    build_schedule,
    compose_reference_root_kick,
    default_margin_out_dir,
    kick_quat_xyzw,
    pick_worst_condition,
    projected_gravity_horizontal,
    write_margin_report,
)
```

Replace the three tests at lines 37-78 with these four:

```python
def _geodesic_deg(q1: torch.Tensor, q2: torch.Tensor) -> float:
    # Geodesic angle between two unit xyzw quaternions (rotation angle of the
    # relative rotation). Left/right mult by a unit quat is an isometry on S^3,
    # so dist(ref, quat_mul(ref, kick)) == angle(kick) exactly.
    dot = (q1 * q2).sum(-1).abs().clamp(max=1.0)
    return float(torch.rad2deg(2.0 * torch.acos(dot)).mean().item())


def test_compose_reference_roll_geodesic_symmetric_from_leaned_spawn():
    yaw = math.radians(40.0)
    roll0 = math.radians(25.0)
    q_yaw = quat_from_angle_axis(
        torch.tensor([yaw]), torch.tensor([[0.0, 0.0, 1.0]]), w_last=True
    )
    q_roll = quat_from_angle_axis(
        torch.tensor([roll0]), torch.tensor([[1.0, 0.0, 0.0]]), w_last=True
    )
    leaned = quat_mul(q_yaw, q_roll, w_last=True)

    plus = compose_reference_root_kick(leaned, "roll", 10.0)
    minus = compose_reference_root_kick(leaned, "roll", -10.0)
    # Fairness invariant: equal geodesic displacement from the reference for ±δ.
    assert _geodesic_deg(plus, leaned) == pytest.approx(10.0, abs=1e-3)
    assert _geodesic_deg(minus, leaned) == pytest.approx(10.0, abs=1e-3)
    # |pg| is NOT symmetric about a leaned reference — that is expected here.
    assert projected_gravity_horizontal(plus) != pytest.approx(
        projected_gravity_horizontal(minus), abs=1e-3
    )


def test_compose_reference_pitch_geodesic_symmetric_from_leaned_spawn():
    yaw = math.radians(-15.0)
    pitch0 = math.radians(18.0)
    q_yaw = quat_from_angle_axis(
        torch.tensor([yaw]), torch.tensor([[0.0, 0.0, 1.0]]), w_last=True
    )
    q_pitch = quat_from_angle_axis(
        torch.tensor([pitch0]), torch.tensor([[0.0, 1.0, 0.0]]), w_last=True
    )
    leaned = quat_mul(q_yaw, q_pitch, w_last=True)
    plus = compose_reference_root_kick(leaned, "pitch", 5.0)
    minus = compose_reference_root_kick(leaned, "pitch", -5.0)
    assert _geodesic_deg(plus, leaned) == pytest.approx(5.0, abs=1e-3)
    assert _geodesic_deg(minus, leaned) == pytest.approx(5.0, abs=1e-3)


def test_compose_reference_amp0_returns_reference_unchanged():
    leaned = quat_from_angle_axis(
        torch.tensor([math.radians(20.0)]),
        torch.tensor([[1.0, 0.0, 0.0]]),
        w_last=True,
    )
    same = compose_reference_root_kick(leaned, "roll", 0.0)
    assert torch.allclose(same, leaned, atol=1e-7)
```

Then update the two `kick_frame` assertions (currently lines 106 and 127) from `"heading_yaw_strip"` to `"reference_body"`:

```python
    assert loaded["kick_frame"] == "reference_body"
```

(Leave `test_kick_quat_pitch_increases_pg_horizontal` and `test_build_schedule_names_axis_sign_amp` untouched — they test `kick_quat_xyzw`/`build_schedule`, which are unchanged.)

- [ ] **Step 2: Run tests — expect FAIL**

```bash
source .venv_wsl/bin/activate
cd /home/annguyen/src/knockout-lab-v2
python -m pytest tests/eval/test_margin_eval.py -v
```

Expected: FAIL — `ImportError` / `AttributeError` on `compose_reference_root_kick`, and the `kick_frame` assertions fail against the old `"heading_yaw_strip"` value.

- [ ] **Step 3: Implement the reference-centered composer in `margin_eval.py`**

In `knockout/eval/margin_eval.py`:

Delete the now-unused import (line 18):

```python
from knockout.eval.heading import yaw_quat_xyzw
```

Change the frame constant and drop the `|pg|` tolerance (lines 24-25):

```python
KICK_FRAME = "reference_body"
```

(Remove the `PG_SYMMETRY_TOL = 0.05` line entirely — it is defined nowhere else; confirmed by repo-wide grep.)

Rename the clean condition (line 36):

```python
CLEAN_REFERENCE = KickCondition(name="clean_reference", axis="roll", amplitude_deg=0.0)
```

Replace `compose_heading_root_rot` (lines 85-97) with:

```python
def compose_reference_root_kick(
    root_rot_xyzw: torch.Tensor,
    axis: str,
    amplitude_deg: float,
) -> torch.Tensor:
    """Body-axis ±kick about the reference pose (amp 0 = reference unchanged).

    ``root_rot_xyzw`` is the env's actual spawn orientation (the per-env clip
    reference). quat_mul(ref, kick) applies the kick in the reference's body
    frame, so kick(+δ) and kick(-δ) are exact inverse rotations: geodesic
    displacement from the reference is |δ| for both signs, for ANY reference.
    """
    if abs(float(amplitude_deg)) < 1e-12:
        return root_rot_xyzw
    kick = kick_quat_xyzw(axis, amplitude_deg, device=root_rot_xyzw.device)
    if kick.shape[0] != root_rot_xyzw.shape[0]:
        kick = kick.expand(root_rot_xyzw.shape[0], -1)
    return quat_mul(root_rot_xyzw, kick, w_last=True)
```

Update `apply_root_orientation_kick` (line 103) to call the new name:

```python
    new_rot = compose_reference_root_kick(root.root_rot, condition.axis, condition.amplitude_deg)
```

Update `run_margin_eval` (line 203) to use `CLEAN_REFERENCE`:

```python
    env.reset = _wrap_reset(env, original_reset, CLEAN_REFERENCE, pg_clean)
```

- [ ] **Step 4: Re-verify the CLI already passes the frame**

`tools/eval/eval_margin.py:11-20,66` imports `KICK_FRAME` from `margin_eval` and passes `kick_frame=KICK_FRAME`. No edit needed — confirm by reading. The `render_worst_condition` path (`margin_eval.py:257-269`) calls `apply_root_orientation_kick`, which now uses the reference-centered composer — no separate change.

- [ ] **Step 5: Run tests — expect PASS**

```bash
python -m pytest tests/eval/test_margin_eval.py tests/eval/test_heading.py -v
```

Expected: PASS. (`test_heading.py` still passes — `heading.py` is untouched.)

- [ ] **Step 6: Commit**

```bash
git add knockout/eval/margin_eval.py tests/eval/test_margin_eval.py
git commit -m "$(cat <<'EOF'
fix: reference-centered margin kicks (geodesic-symmetric)

Replace yaw-strip heading kick with body-axis +/-delta about the clip's
own spawn pose. Fairness invariant is geodesic-to-reference (equal for
+/-delta on a leaned reference); delta=0 reproduces the clean det-eval.
Drop the |pg|-symmetry assertion, invalid for a leaned reference.
EOF
)"
```

---

### Task 2: Recalibrate amplitudes on the reference frame (Genesis)

**Files:**
- Modify: `tools/eval/calibrate_root_kick.py`
- Possibly modify: `MARGIN_ROOT_KICK_DEG` comment/tuple in `margin_eval.py` if calibration drops an amplitude

- [ ] **Step 1: Center calibration on the clip reference pose**

Rewrite `tools/eval/calibrate_root_kick.py` so it (a) imports the new composer, (b) reads the clip reference pose from the env after RSI, and (c) kicks about that reference — mirroring the margin path (keep reference `root_pos` + `dof_pos`, kick only the rotation). Replace the file body with:

```python
"""Genesis zero-action tip calibration for margin root-kick amplitudes.

Does NOT train. Spawns soma23, resets to the clip reference pose, applies
reference-centered pitch/roll kicks (body-axis +/-delta about the reference,
same as margin_eval), and steps with zero action.

Usage:
  source .venv_wsl/bin/activate
  export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
  python -m tools.eval.calibrate_root_kick --amplitudes-deg 5,10,15 --max-steps 120
"""
from __future__ import annotations

import argparse

import torch
from protomotions.simulator.base_simulator.simulator_state import ResetState, StateConversion
from protomotions.utils.rotations import quat_rotate_inverse

from knockout.eval.harness import GenesisEvalSession
from knockout.eval.margin_eval import compose_reference_root_kick

STAND_MOTION_FILE = "runs/stand_probe/idle_loop_v1/stand_motion.pt"


def _horizontal_pg(root_rot_xyzw: torch.Tensor) -> float:
    g = torch.tensor([[0.0, 0.0, -1.0]], device=root_rot_xyzw.device, dtype=root_rot_xyzw.dtype)
    pg = quat_rotate_inverse(root_rot_xyzw, g, w_last=True)
    return float(pg[0, :2].norm().item())


def _geodesic_deg(q1: torch.Tensor, q2: torch.Tensor) -> float:
    dot = (q1 * q2).sum(-1).abs().clamp(max=1.0)
    return float(torch.rad2deg(2.0 * torch.acos(dot))[0].item())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--amplitudes-deg", default="5,10,15")
    parser.add_argument("--max-steps", type=int, default=120)
    args = parser.parse_args()
    amps = [float(x) for x in args.amplitudes_deg.split(",")]

    session = GenesisEvalSession(
        motion_file=STAND_MOTION_FILE, device="cuda", motion_id=0
    )
    session.setup()
    try:
        env = session.env
        device = session.device
        env_ids = torch.tensor([0], device=device, dtype=torch.long)
        zero_action = torch.zeros(1, env.robot_config.number_of_actions, device=device)

        # setup() already reset to the frame-0 reference (init_start_prob=1.0);
        # capture the reference pose the margin kick centers on.
        env.reset()
        ref_root = env.simulator.get_root_state(env_ids)
        ref_dof = env.simulator.get_dof_state(env_ids)
        ref_root_pos = ref_root.root_pos.clone()
        ref_root_rot = ref_root.root_rot.clone()
        ref_dof_pos = ref_dof.dof_pos.clone()
        num_dofs = ref_dof_pos.shape[-1]
        default_height = float(env.robot_config.default_root_height)
        pg_ref = _horizontal_pg(ref_root_rot)
        print(f"reference pg_horizontal={pg_ref:.4f}")

        for axis in ("pitch", "roll"):
            for amp in amps:
                kicked = compose_reference_root_kick(ref_root_rot, axis, amp)
                reset_state = ResetState(
                    root_pos=ref_root_pos,
                    root_rot=kicked,
                    root_vel=torch.zeros(1, 3, device=device),
                    root_ang_vel=torch.zeros(1, 3, device=device),
                    dof_pos=ref_dof_pos,
                    dof_vel=torch.zeros(1, num_dofs, device=device),
                    state_conversion=StateConversion.COMMON,
                )
                env.simulator.reset_envs(reset_state, None, env_ids)
                geo = _geodesic_deg(
                    env.simulator.get_root_state(env_ids).root_rot, ref_root_rot
                )
                pg0 = _horizontal_pg(env.simulator.get_root_state(env_ids).root_rot)
                tip_step = None
                for t in range(args.max_steps):
                    env.simulator.step(zero_action)
                    pg = _horizontal_pg(env.simulator.get_root_state(env_ids).root_rot)
                    height = float(env.simulator.get_root_state(env_ids).root_pos[0, 2].item())
                    if tip_step is None and (pg > 0.7 or height < default_height * 0.5):
                        tip_step = t
                        break
                print(
                    f"axis={axis} amp_deg={amp} geodesic_deg={geo:.2f} pg0={pg0:.4f} "
                    f"tip_step={tip_step} "
                    f"ok_visible={abs(geo - amp) < 0.5} "
                    f"ok_not_instant={tip_step is None or tip_step >= 2}"
                )
    finally:
        session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

Note: `ok_visible` now checks the kick landed at the intended geodesic magnitude (`geodesic_deg ≈ amp`), which is the correct visibility test for a reference-centered kick — `pg0` alone is meaningless when the reference is already leaned.

- [ ] **Step 2: Run calibration on Genesis**

```bash
source .venv_wsl/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
python -m tools.eval.calibrate_root_kick --amplitudes-deg 5,10,15 --max-steps 120
```

Expected: prints `reference pg_horizontal≈0.29` (the ≈16.8° clip lean), then for each `axis ∈ {pitch, roll}` × `amp ∈ {5,10,15}`: `geodesic_deg≈amp`, `ok_visible=True`, `ok_not_instant=True`. If a 15° condition tips instantly (`tip_step < 2`), drop 15° from `MARGIN_ROOT_KICK_DEG` and record it in the commit message. If a 5° condition reports `ok_visible=False` (geodesic ≠ amp), STOP — that means the composer/convention is wrong, not a calibration outcome.

- [ ] **Step 3: Refresh the constant comment in `margin_eval.py`**

Update the comment above `MARGIN_ROOT_KICK_DEG` (lines 20-22) to cite the 2026-07-13 reference-frame calibration:

```python
# Locked by tools/eval/calibrate_root_kick.py Genesis zero-action calibration
# (2026-07-13 reference frame): all {5,10,15}° reference-centered kicks reach
# geodesic_deg==amp and pass ok_not_instant from the clip reference pose.
MARGIN_ROOT_KICK_DEG: tuple[float, ...] = (5.0, 10.0, 15.0)
```

- [ ] **Step 4: Commit**

```bash
git add tools/eval/calibrate_root_kick.py knockout/eval/margin_eval.py
git commit -m "$(cat <<'EOF'
chore: recalibrate margin kick amplitudes on reference frame

Zero-action tip check now centers on the clip reference pose and kicks
body-axis +/-delta about it; confirm geodesic_deg==amp and not-instant.
EOF
)"
```

---

### Task 3: Catalog update

**Files:**
- Modify: `docs/eval-gates-catalog.md` (Margin eval row, line 26)

- [ ] **Step 1: Rewrite the Margin eval row**

Replace the current row (line 26) with a reference-centered description:

```markdown
| **Margin eval (root orientation)** | Recovery margin under reference-centered pitch/roll kicks (body-axis ±{5,10,15}° about the clip's own spawn pose) vs the reference (δ=0) clean baseline; fairness invariant = geodesic-to-reference (equal for ±δ) | Report-only JSON (`margin_report.json`, `kick_frame: reference_body`); compare-to 0.45 m printed, not a hard gate. Supersedes heading-yaw-strip v2 (`2026-07-13-heading-relative-margin-kick-design.md`) and world-fixed v1 (`2026-07-12-margin-roll-asymmetry-investigation.md`); see `2026-07-13-reference-centered-margin-eval-design.md`. | After clean-spawn det eval PASSes (`tools/eval/eval_margin.py`) |
```

- [ ] **Step 2: Commit**

```bash
git add docs/eval-gates-catalog.md
git commit -m "docs: margin eval catalog notes reference-centered kicks"
```

---

### Task 4: Genesis margin re-run + sanity read

**Files:** (artifacts only under `runs/eval/.../margin/`)

- [ ] **Step 1: Run the margin eval**

```bash
source .venv_wsl/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
export PYOPENGL_PLATFORM=osmesa
export MUJOCO_GL=osmesa
python -m tools.eval.eval_margin \
  --checkpoint runs/stand_short_probe_idle_loop_v2/last.ckpt \
  --render-worst
```

Expected:
- Overwrites `runs/eval/stand_short_probe_idle_loop_v2/margin/margin_report.json`
- `kick_frame == "reference_body"`
- **Clean (δ=0) `gt_error` ≈ 0.057** (the deterministic-eval value) — this is the built-in center-is-right check. If clean gt_error is instead ≈1.2 m (the old heading-clean failure), STOP — the composer is not returning the reference at δ=0.
- Worst visual under `margin/visual/`.

- [ ] **Step 2: Sanity-print the recovery table (geodesic-centered)**

```bash
python3 - <<'PY'
import json
r=json.load(open("runs/eval/stand_short_probe_idle_loop_v2/margin/margin_report.json"))
assert r["kick_frame"]=="reference_body", r["kick_frame"]
print("clean:", r["clean"])
for c in r["conditions"]:
    m=c["metrics"]
    print(f'{c["name"]:>10}  gt_error={m.get("eval/gt_error/mean"):.3f} '
          f'success={m.get("eval/success_rate")} '
          f'delta={c["delta_gt_error_vs_clean"]:.3f} '
          f'pg={c["pg_horizontal_after_kick"]}')
print("worst:", r["worst_condition"])
PY
```

Expected: clean `eval/gt_error/mean` ≈ 0.057; each condition prints its gt_error, success, delta-vs-clean, and (info-only) post-kick `|pg|`. `|pg|` will differ between +δ and −δ — that is expected and not an error.

- [ ] **Step 3: Do not commit run artifacts.** Leave `runs/eval/...` untracked (matches prior practice). No commit in this task unless code changed during the smoke run.

---

### Task 5: Human read + ledger (STOP)

**Files:**
- Modify: `docs/run-ledger.md` (reference-centered Decisions)
- Modify: `docs/superpowers/specs/2026-07-13-reference-centered-margin-eval-design.md` (append a short "Result" note)

- [ ] **Step 1: Human read checklist**

From the new report:

1. Confirm clean (δ=0) gt_error ≈ det-eval 0.057 (center is right).
2. Table: each condition gt_error, success, delta vs clean.
3. Read the basin symmetrically in **geodesic** terms: at ±5°/±10°/±15° roll and pitch, how far can the policy be displaced from the reference and still return (success 1, gt_error near clean)? Is it symmetric about the reference?
4. This is an **eval read that scopes the later training-distribution spec** — it does NOT trigger training. Record the measured basin (which axis/sign is weakest, at what δ recovery breaks) as the input to that spec.
5. Phase 2 stand exit: **still unclaimed**.

- [ ] **Step 2: Append the result to the design doc**

Under a new `## Result (2026-07-13)` heading in `docs/superpowers/specs/2026-07-13-reference-centered-margin-eval-design.md`, record: clean gt_error (vs 0.057 expected), the per-axis ±δ recovery table, and the measured basin summary (weakest axis/sign + break-point δ). Use `≈`, not `~`.

- [ ] **Step 3: Update ledger Decisions**

Append a reference-centered margin entry to `docs/run-ledger.md` (use `≈`, not `~`):

- Date, `kick_frame: reference_body`, clean gt_error/success (confirm ≈0.057 reproduced), per-axis ±δ recovery summary, worst condition.
- Explicit: this is a re-centered eval read (not a run); it supersedes the heading-clean row's misleading 1.22 m baseline (that baseline was off-reference, not a policy failure). Training-distribution spec is separate and not yet written. Phase 2: unclaimed.

- [ ] **Step 4: Commit docs**

```bash
git add docs/run-ledger.md docs/superpowers/specs/2026-07-13-reference-centered-margin-eval-design.md
git commit -m "$(cat <<'EOF'
docs: reference-centered margin read for idle_loop_v2

Record fair (geodesic-centered) recovery basin; clean delta=0 reproduces
det-eval. Scopes the separate training-distribution spec; Phase 2
unclaimed; no train fired.
EOF
)"
```

- [ ] **Step 5: STOP**

Do not start the training-distribution change, Path B train, or a second clip in this plan. The eval read is the input to a **separate** training-distribution spec, written next only if the basin read warrants it.

---

## Self-review (plan vs spec)

| Spec requirement | Task |
|---|---|
| Kick = `quat_mul(ref_root_rot, kick(±δ))`, body axes, amp 0 → reference | Task 1 (`compose_reference_root_kick`) |
| Center = env's actual post-reset spawn pose (per-env clip reference) | Task 1 (`apply_root_orientation_kick` reads `root.root_rot`), Task 2 (calibration reads reference) |
| Fairness invariant = geodesic-to-reference = δ both signs; `|pg|` info-only | Task 1 tests; Task 4 Step 2 |
| Clean = δ=0 = reference; reproduces det-eval ≈0.057 | Task 1 (amp0 identity test), Task 4 Step 1 (sanity gate) |
| Amplitudes 5/10/15, both axes ± | `MARGIN_ROOT_KICK_DEG`/`MARGIN_AXES` unchanged; recalibrated Task 2 |
| `KICK_FRAME = "reference_body"` | Task 1 |
| Drop `PG_SYMMETRY_TOL` assertion | Task 1 Step 3 |
| Replace heading-strip (no dual mode) | Task 1 (rename + delete old composer) |
| `heading.py` kept for `clip_topology` | File structure note; Task 1 leaves it untouched |
| Catalog + ledger updates | Task 3 / Task 5 |
| Eval-only gate; scopes separate training spec; no train | Task 5 Steps 1,4,5 |

No TBD placeholders. Type consistency: `compose_reference_root_kick`, `KICK_FRAME` (`"reference_body"`), `CLEAN_REFERENCE`, `kick_quat_xyzw` used consistently across margin_eval, tests, calibration, and CLI.
