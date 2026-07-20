# Heading-Relative Margin Kick Implementation Plan

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace world-fixed margin root kicks with yaw-strip + body-axis ±roll/±pitch so mirrored leans have equal `|pg|`, then recalibrate, re-run report-only margin on `idle_loop_v2`, and stop for a human Path B read.

**Architecture:** Promote a single yaw helper; change `apply_root_orientation_kick` to heading-relative body-right composition; wrap **clean** eval with amp-0 yaw-strip; calibrate and smoke on Genesis; overwrite `margin_report.json` with `kick_frame: "heading_yaw_strip"`. No train, no vendor edits.

**Tech Stack:** ProtoMotions `@ d85bc21`, Genesis, PyTorch, `protomotions.utils.rotations` (`quat_from_angle_axis`, `quat_mul`, `quat_rotate_inverse`, `w_last=True`), pytest. Venv: `source .venv_wsl/bin/activate`. GPU: `LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH`. Headless: `PYOPENGL_PLATFORM=osmesa` / `MUJOCO_GL=osmesa`.

**Spec:** `docs/superpowers/specs/2026-07-13-heading-relative-margin-kick-design.md`

**Prior art:** `docs/superpowers/specs/2026-07-12-margin-roll-asymmetry-investigation.md` (why v1 roll± is invalid); `knockout/eval/margin_eval.py`; `tests/eval/test_margin_eval.py`.

---

## File structure

| Path | Responsibility |
|---|---|
| `knockout/eval/heading.py` | Single source: `yaw_from_quat_xyzw`, `yaw_quat_xyzw` |
| `knockout/eval/checks/clip_topology.py` | Import yaw helper (delete local `_extract_yaw` copy) |
| `knockout/eval/margin_eval.py` | Heading kick + clean yaw-strip; report `kick_frame` |
| `tools/eval/calibrate_root_kick.py` | Calibrate using same heading kick helpers |
| `tests/eval/test_heading.py` | CPU yaw extract / yaw-quat checks |
| `tests/eval/test_margin_eval.py` | Symmetry from leaned spawn; report metadata |
| `docs/eval-gates-catalog.md` | Heading-relative note |
| `docs/run-ledger.md` | Fair margin Decisions after Task 5–6 |

**Out of scope:** Path B train; dual kick modes; Phase 2 claim; reward changes.

**Locked constants (re-confirm in Task 3):**

```python
MARGIN_ROOT_KICK_DEG: tuple[float, ...] = (5.0, 10.0, 15.0)
MARGIN_AXES: tuple[str, ...] = ("pitch", "roll")
KICK_FRAME = "heading_yaw_strip"
PG_SYMMETRY_TOL = 0.05
```

---

### Task 1: Shared yaw helper (TDD)

**Files:**
- Create: `knockout/eval/heading.py`
- Create: `tests/eval/test_heading.py`
- Modify: `knockout/eval/checks/clip_topology.py` (import shared yaw)

- [ ] **Step 1: Write failing tests**

```python
# tests/eval/test_heading.py
import math

import torch
from protomotions.utils.rotations import quat_from_angle_axis, quat_mul, quat_rotate_inverse

from knockout.eval.heading import yaw_from_quat_xyzw, yaw_quat_xyzw


def test_yaw_from_identity_is_zero():
    q = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    assert float(yaw_from_quat_xyzw(q)[0]) == pytest.approx(0.0, abs=1e-6)


def test_yaw_quat_round_trip_90_deg():
    import pytest

    yaw = math.radians(90.0)
    q = quat_from_angle_axis(
        torch.tensor([yaw]), torch.tensor([[0.0, 0.0, 1.0]]), w_last=True
    )
    got = float(yaw_from_quat_xyzw(q)[0])
    assert got == pytest.approx(yaw, abs=1e-5)
    yq = yaw_quat_xyzw(q)
    # yaw-only must be upright: horizontal projected gravity ~ 0
    g = torch.tensor([[0.0, 0.0, -1.0]])
    pg = quat_rotate_inverse(yq, g, w_last=True)
    assert float(pg[0, :2].norm()) < 1e-5


def test_yaw_strip_drops_pitch_roll_keeps_heading():
    import pytest

    # 30° yaw, then 20° pitch (body) — strip must keep ~30° yaw and upright
    yaw = math.radians(30.0)
    pitch = math.radians(20.0)
    q_yaw = quat_from_angle_axis(
        torch.tensor([yaw]), torch.tensor([[0.0, 0.0, 1.0]]), w_last=True
    )
    q_pitch = quat_from_angle_axis(
        torch.tensor([pitch]), torch.tensor([[0.0, 1.0, 0.0]]), w_last=True
    )
    leaned = quat_mul(q_yaw, q_pitch, w_last=True)
    stripped = yaw_quat_xyzw(leaned)
    assert float(yaw_from_quat_xyzw(stripped)[0]) == pytest.approx(yaw, abs=1e-4)
    g = torch.tensor([[0.0, 0.0, -1.0]])
    pg = quat_rotate_inverse(stripped, g, w_last=True)
    assert float(pg[0, :2].norm()) < 1e-4
```

Add `import pytest` at top of the test file (fix the inline imports above when writing the real file — use a single top-level `import pytest`).

- [ ] **Step 2: Run tests — expect FAIL**

```bash
source .venv_wsl/bin/activate
cd /home/annguyen/src/knockout-lab-v2
python -m pytest tests/eval/test_heading.py -v
```

Expected: FAIL (module missing).

- [ ] **Step 3: Implement helper**

```python
# knockout/eval/heading.py
"""Yaw / heading helpers for COMMON xyzw quaternions (single source of truth)."""
from __future__ import annotations

import torch
from protomotions.utils.rotations import quat_from_angle_axis


def yaw_from_quat_xyzw(root_rot_xyzw: torch.Tensor) -> torch.Tensor:
    """Yaw about world Z from xyzw quaternion (closed-form)."""
    x, y, z, w = root_rot_xyzw.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def yaw_quat_xyzw(root_rot_xyzw: torch.Tensor) -> torch.Tensor:
    """Upright quaternion with the same world-Z yaw as ``root_rot_xyzw``."""
    yaw = yaw_from_quat_xyzw(root_rot_xyzw)
    z_axis = torch.zeros(root_rot_xyzw.shape[0], 3, device=root_rot_xyzw.device, dtype=root_rot_xyzw.dtype)
    z_axis[:, 2] = 1.0
    return quat_from_angle_axis(yaw, z_axis, w_last=True)
```

- [ ] **Step 4: Point clip_topology at the shared helper**

In `knockout/eval/checks/clip_topology.py`:

- Delete `_extract_yaw`.
- Add: `from knockout.eval.heading import yaw_from_quat_xyzw`
- Replace `_extract_yaw(root_rot)` with `yaw_from_quat_xyzw(root_rot)`.

- [ ] **Step 5: Run tests — expect PASS**

```bash
python -m pytest tests/eval/test_heading.py tests/eval/test_clip_topology.py -v
```

Expected: PASS (if `test_clip_topology` path differs, run `pytest tests/eval/ -k clip_topology`).

- [ ] **Step 6: Commit**

```bash
git add knockout/eval/heading.py tests/eval/test_heading.py knockout/eval/checks/clip_topology.py
git commit -m "$(cat <<'EOF'
feat: shared yaw_quat helper for heading-relative margin

Promote clip_topology yaw extract to knockout.eval.heading so margin
kicks and topology checks share one formula.
EOF
)"
```

---

### Task 2: Heading-relative kick + clean yaw-strip (TDD)

**Files:**
- Modify: `knockout/eval/margin_eval.py`
- Modify: `tests/eval/test_margin_eval.py`

- [ ] **Step 1: Write failing symmetry + metadata tests**

Append to `tests/eval/test_margin_eval.py`:

```python
import math

from knockout.eval.margin_eval import (
    KickCondition,
    KICK_FRAME,
    compose_heading_root_rot,
    projected_gravity_horizontal,
)


def test_compose_heading_roll_symmetric_from_leaned_spawn():
    # Leaned spawn: 40° yaw + 25° roll (body) — old world-left kick was asymmetric here
    yaw = math.radians(40.0)
    roll0 = math.radians(25.0)
    q_yaw = quat_from_angle_axis(
        torch.tensor([yaw]), torch.tensor([[0.0, 0.0, 1.0]]), w_last=True
    )
    q_roll = quat_from_angle_axis(
        torch.tensor([roll0]), torch.tensor([[1.0, 0.0, 0.0]]), w_last=True
    )
    leaned = quat_mul(q_yaw, q_roll, w_last=True)

    plus = compose_heading_root_rot(leaned, "roll", 10.0)
    minus = compose_heading_root_rot(leaned, "roll", -10.0)
    pg_p = projected_gravity_horizontal(plus)
    pg_m = projected_gravity_horizontal(minus)
    assert abs(pg_p - pg_m) < 0.05
    assert pg_p > 0.1


def test_compose_heading_pitch_symmetric_from_leaned_spawn():
    yaw = math.radians(-15.0)
    pitch0 = math.radians(18.0)
    q_yaw = quat_from_angle_axis(
        torch.tensor([yaw]), torch.tensor([[0.0, 0.0, 1.0]]), w_last=True
    )
    q_pitch = quat_from_angle_axis(
        torch.tensor([pitch0]), torch.tensor([[0.0, 1.0, 0.0]]), w_last=True
    )
    leaned = quat_mul(q_yaw, q_pitch, w_last=True)
    plus = compose_heading_root_rot(leaned, "pitch", 5.0)
    minus = compose_heading_root_rot(leaned, "pitch", -5.0)
    assert abs(projected_gravity_horizontal(plus) - projected_gravity_horizontal(minus)) < 0.05


def test_compose_heading_amp0_is_upright():
    leaned = quat_from_angle_axis(
        torch.tensor([math.radians(20.0)]),
        torch.tensor([[1.0, 0.0, 0.0]]),
        w_last=True,
    )
    upright = compose_heading_root_rot(leaned, "roll", 0.0)
    assert projected_gravity_horizontal(upright) < 1e-5


def test_write_margin_report_includes_kick_frame(tmp_path: Path):
    out = tmp_path / "margin_report.json"
    write_margin_report(
        out,
        checkpoint="/c/last.ckpt",
        simulator="genesis",
        gate_profile="stand_readiness_v1",
        compare_to_gt_error_m=0.45,
        clean={"eval/gt_error/mean": 0.05, "eval/success_rate": 1.0},
        conditions=[],
        worst_condition=None,
        human_notes=None,
        kick_frame=KICK_FRAME,
    )
    loaded = json.loads(out.read_text())
    assert loaded["kick_frame"] == "heading_yaw_strip"
```

Fix the first test body: remove the duplicate mistaken `q_roll` about Y — only keep roll about X.

Update existing `test_kick_quat_pitch_increases_pg_horizontal` if it still uses world-left `quat_mul(kick, identity)` — that remains valid for `kick_quat_xyzw` alone; leave it.

Update `test_write_margin_report_round_trip` to pass `kick_frame=KICK_FRAME` (required kwarg).

- [ ] **Step 2: Run — expect FAIL**

```bash
python -m pytest tests/eval/test_margin_eval.py -v
```

Expected: FAIL on missing `compose_heading_root_rot` / `KICK_FRAME` / `kick_frame` kwarg.

- [ ] **Step 3: Implement composition + wire apply/reset**

In `knockout/eval/margin_eval.py`:

```python
from knockout.eval.heading import yaw_quat_xyzw

KICK_FRAME = "heading_yaw_strip"

def compose_heading_root_rot(
    root_rot_xyzw: torch.Tensor,
    axis: str,
    amplitude_deg: float,
) -> torch.Tensor:
    """Yaw-strip ``root_rot``, then body-right ±kick (amp 0 = upright heading)."""
    yaw_rot = yaw_quat_xyzw(root_rot_xyzw)
    if abs(float(amplitude_deg)) < 1e-12:
        return yaw_rot
    kick = kick_quat_xyzw(axis, amplitude_deg, device=root_rot_xyzw.device)
    if kick.shape[0] == 1 and yaw_rot.shape[0] > 1:
        kick = kick.expand(yaw_rot.shape[0], -1)
    elif kick.shape[0] != yaw_rot.shape[0]:
        kick = kick.expand(yaw_rot.shape[0], -1)
    return quat_mul(yaw_rot, kick, w_last=True)


def apply_root_orientation_kick(env, env_ids: torch.Tensor, condition: KickCondition) -> float:
    root = env.simulator.get_root_state(env_ids)
    dof = env.simulator.get_dof_state(env_ids)
    new_rot = compose_heading_root_rot(root.root_rot, condition.axis, condition.amplitude_deg)
    n = env_ids.numel()
    num_dofs = dof.dof_pos.shape[-1]
    reset_state = ResetState(
        root_pos=root.root_pos,
        root_rot=new_rot,
        root_vel=torch.zeros(n, 3, device=env.device),
        root_ang_vel=torch.zeros(n, 3, device=env.device),
        dof_pos=dof.dof_pos,
        dof_vel=torch.zeros(n, num_dofs, device=env.device),
        state_conversion=StateConversion.COMMON,
    )
    env.simulator.reset_envs(reset_state, None, env_ids)
    return projected_gravity_horizontal(env.simulator.get_root_state(env_ids).root_rot)
```

Update `write_margin_report` to require `kick_frame: str` and include it in the JSON payload.

Update `run_margin_eval` so **clean** also uses a reset wrapper:

```python
CLEAN_HEADING = KickCondition(name="clean_heading", axis="roll", amplitude_deg=0.0)

def _wrap_reset(env, original_reset, condition: KickCondition, pg_after: dict):
    def reset_with_kick(*args, **kwargs):
        obs, info = original_reset(*args, **kwargs)
        env_ids = args[0] if args else torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
        pg_after["value"] = apply_root_orientation_kick(env, env_ids, condition)
        return env.get_obs(), info
    return reset_with_kick

# clean pass:
pg_clean = {"value": None}
env.reset = _wrap_reset(env, original_reset, CLEAN_HEADING, pg_clean)
try:
    clean_log, _, _ = run_full_eval(agent)
finally:
    env.reset = original_reset
```

Same wrapper for each schedule condition (existing loop). Store `pg_horizontal_after_kick` for clean optionally in report under `clean["pg_horizontal_after_kick"]` if easy — not required.

Update `tools/eval/eval_margin.py` `write_margin_report(...)` call to pass `kick_frame=KICK_FRAME`.

- [ ] **Step 4: Run tests — expect PASS**

```bash
python -m pytest tests/eval/test_margin_eval.py tests/eval/test_heading.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add knockout/eval/margin_eval.py tests/eval/test_margin_eval.py tools/eval/eval_margin.py
git commit -m "$(cat <<'EOF'
fix: heading-relative margin kicks with yaw-strip clean

Replace world-fixed quat_mul(kick, root) with yaw-strip + body-right
kick so ±roll/pitch have equal |pg|; clean baseline is upright heading.
EOF
)"
```

---

### Task 3: Recalibrate amplitudes on heading frame (Genesis)

**Files:**
- Modify: `tools/eval/calibrate_root_kick.py`
- Possibly modify: `MARGIN_ROOT_KICK_DEG` comment / tuple in `margin_eval.py` if calibration fails

- [ ] **Step 1: Point calibration at shared helpers**

Replace local `_kick_quat` / identity kick with:

```python
from knockout.eval.margin_eval import compose_heading_root_rot, kick_quat_xyzw
from knockout.eval.heading import yaw_quat_xyzw
```

For each axis/amp: start from a **yawed leaned** or simply identity root, set
`root_rot = compose_heading_root_rot(identity_or_default, axis, amp)`, reset, step zero-action.

Minimal match to margin path:

```python
identity = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device)
# Optional: use a non-zero yaw to prove heading frame
yawed = compose_heading_root_rot(
    quat_from_angle_axis(
        torch.tensor([math.radians(35.0)], device=device),
        torch.tensor([[0.0, 0.0, 1.0]], device=device),
        w_last=True,
    ),
    "roll",
    0.0,
)  # upright at 35° yaw
kicked = compose_heading_root_rot(yawed, axis, amp)
```

Actually `compose_heading_root_rot(yawed_upright, axis, amp)` is enough — first arg only needs correct yaw.

Keep print format: `ok_visible` / `ok_not_instant`.

- [ ] **Step 2: Run calibration**

```bash
source .venv_wsl/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
python -m tools.eval.calibrate_root_kick --amplitudes-deg 5,10,15 --max-steps 120
```

Expected: all pitch/roll × {5,10,15} print `ok_visible=True ok_not_instant=True`. If 15° fails instant tip, drop from `MARGIN_ROOT_KICK_DEG` and document in commit message. If 5° invisible, STOP and escalate to human (do not invent a new floor silently beyond noting it).

- [ ] **Step 3: Refresh constant comment in `margin_eval.py`** with calibration date 2026-07-13 and heading-frame note.

- [ ] **Step 4: Commit**

```bash
git add tools/eval/calibrate_root_kick.py knockout/eval/margin_eval.py
git commit -m "$(cat <<'EOF'
chore: recalibrate margin kick amplitudes on heading frame

Zero-action tip check on yaw-strip + body kick; lock MARGIN_ROOT_KICK_DEG
from Genesis evidence.
EOF
)"
```

---

### Task 4: Catalog + docs touch

**Files:**
- Modify: `docs/eval-gates-catalog.md` (Margin eval row)

- [ ] **Step 1: Update catalog row**

Change the Margin eval row to state kicks are **heading-relative** (yaw-strip then body pitch/roll); clean baseline is upright heading; world-fixed v1 superseded — see asymmetry investigation + heading-relative design specs.

- [ ] **Step 2: Commit**

```bash
git add docs/eval-gates-catalog.md
git commit -m "docs: margin eval catalog notes heading-relative kicks"
```

---

### Task 5: Genesis margin re-run + worst visual

**Files:** (artifacts only under `runs/eval/.../margin/`)

- [ ] **Step 1: Run margin eval**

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
- `kick_frame == "heading_yaw_strip"`
- For each amp, `|pg(+)-pg(-)| < 0.05` on roll and pitch rows
- Worst visual under `margin/visual/`

- [ ] **Step 2: Sanity-print mirrored |pg|**

```bash
python3 - <<'PY'
import json
from collections import defaultdict
r=json.load(open("runs/eval/stand_short_probe_idle_loop_v2/margin/margin_report.json"))
assert r["kick_frame"]=="heading_yaw_strip"
by={}
for c in r["conditions"]:
    by.setdefault((c["axis"], abs(c["amplitude_deg"])), {})[c["amplitude_deg"]]=c["pg_horizontal_after_kick"]
for k,v in sorted(by.items()):
    a=abs(next(iter(v)))
    print(k, "pg+", v[a], "pg-", v[-a], "diff", abs(v[a]-v[-a]))
print("clean", r["clean"])
print("worst", r["worst_condition"])
PY
```

If any `|pg|` diff ≥ 0.05 on Genesis readback, STOP — treat as bug (do not proceed to human Path B on a broken frame).

- [ ] **Step 3: Commit tooling only if code changed during smoke; do not commit large mp4s unless repo already tracks them.** Prefer leaving `runs/eval/...` untracked (matches prior practice).

---

### Task 6: Human read + ledger (STOP)

**Files:**
- Modify: `docs/run-ledger.md` (v2 Decisions only)

- [ ] **Step 1: Human read checklist**

From the new report:

1. Confirm `|pg|` symmetry (Task 5).
2. Table: each condition `gt_error`, `success`, delta vs heading-clean.
3. Compare ±5° roll and ±5° pitch — is recovery directionally fair?
4. Path B tripwire (spec): **only if** smallest fair kick (±5°) clearly collapses (success 0 and gt_error ≫ 0.45 on the weaker or both signs). Otherwise **do not** train.
5. Phase 2 stand exit: **still unclaimed**.

- [ ] **Step 2: Update ledger Decisions**

Append under v2 Decisions (use `≈`, not `~`):

- Heading-relative margin re-run date, `kick_frame`, clean gt_error/success, worst condition, note that v1 world-fixed roll± table remains invalid (pointer to investigation).
- Explicit: Path B fired? yes/no. Phase 2 claimed? no.

- [ ] **Step 3: Commit docs**

```bash
git add docs/run-ledger.md
git commit -m "$(cat <<'EOF'
docs: ledger heading-relative margin read for idle_loop_v2

Record fair margin numbers after yaw-strip kick fix; Path B / Phase 2
status per human tripwire.
EOF
)"
```

- [ ] **Step 4: STOP**

Do not start Path B, EV work, or a second clip in this plan. If Path B tripwire met, write a **new** plan.

---

## Self-review (plan vs spec)

| Spec requirement | Task |
|---|---|
| Yaw-strip + body-right ±kick | Task 2 |
| Replace world-fixed (no dual mode) | Task 2 |
| Clean = amp-0 heading | Task 2 `CLEAN_HEADING` |
| Amplitudes (5,10,15) + recalibrate | Task 3 |
| Shared yaw formula | Task 1 |
| Symmetry CPU tests | Task 2 |
| `kick_frame` in report | Task 2 / 5 |
| Catalog + ledger | Task 4 / 6 |
| Path B / Phase 2 out of scope | Task 6 STOP |
| Genesis overwrite report + visual | Task 5 |

No TBD placeholders. Types: `compose_heading_root_rot`, `KICK_FRAME`, `yaw_quat_xyzw` used consistently.
