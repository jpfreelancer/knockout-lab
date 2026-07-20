# Stand Probe Margin Eval Implementation Plan

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Genesis margin probe that reports clean vs root-orientation-kick tracking on `stand_short_probe_idle_loop_v2/last.ckpt` (report-only), then stop for a human read — no train fallback, EV-gate change, or second clip in this plan.

**Architecture:** Reuse `knockout.eval.checkpoint_eval.load_inference_agent` / `run_full_eval`. Pure quaternion helpers + schedule live in `knockout/eval/margin_eval.py`. Kicked conditions wrap `env.reset` so MimicEvaluator’s post-reset obs already sees the kick (COMMON-API `ResetState`, xyzw). CLI `tools/eval/eval_margin.py` writes `runs/eval/<run_id>/margin/margin_report.json` and optional worst-case visual via existing `record_mean_action_poses` + MuJoCo render. No vendor edits; no reward changes.

**Tech Stack:** ProtoMotions `@ d85bc21`, Genesis, PyTorch, `protomotions.utils.rotations` (`quat_from_angle_axis`, `quat_mul`, `quat_rotate_inverse`, `w_last=True`), MuJoCo oracle render, pytest. Venv: `source .venv_wsl/bin/activate`. GPU: `LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH`. Headless MuJoCo: `MUJOCO_GL=osmesa` / `PYOPENGL_PLATFORM=osmesa`.

**Spec:** `docs/superpowers/specs/2026-07-12-stand-probe-margin-eval-design.md`

---

## File structure

| Path | Responsibility |
|---|---|
| `knockout/eval/margin_eval.py` | Kick schedule constants, xyzw root kick, projected-gravity helper, report JSON writer, `run_margin_eval` orchestration, reset-wrapper for kicked MimicEvaluator passes |
| `tools/eval/eval_margin.py` | CLI → report (+ optional `--render-worst`) |
| `tools/eval/calibrate_root_kick.py` | One-shot Genesis zero-action tip calibration → prints chosen amplitudes (feeds Task 1 constants) |
| `tests/eval/test_margin_eval.py` | CPU unit tests (schedule, quat kick, report shape) — no Genesis |
| `docs/eval-gates-catalog.md` | Add post-training **Margin eval (root orientation)** row |
| `docs/run-ledger.md` | After smoke: append margin artifact paths under v2 Decisions (no new row) |

**Out of scope this plan (spec fall backs / path B):** train-with-kick short probe; EV∝`return_std` gate; second stand clip. After Task 6 human read, STOP unless path B tripwire is clearly met — then write a **new** plan for path B.

---

## Locked constants (after Task 1 calibration)

Provisional schedule for coding against; Task 1 **must** confirm or replace these numbers in `margin_eval.py` before Genesis smoke:

```python
# knockout/eval/margin_eval.py — single source of truth
MARGIN_ROOT_KICK_DEG: tuple[float, ...] = (5.0, 10.0, 15.0)
MARGIN_AXES: tuple[str, ...] = ("pitch", "roll")  # world Y = pitch, world X = roll
DEFAULT_MARGIN_CHECKPOINT = Path("runs/stand_short_probe_idle_loop_v2/last.ckpt")
```

Conditions = every axis × every amplitude × both signs → names like `pitch_+5`, `pitch_-5`, `roll_+10`, …

Calibration accept rule (Task 1): for each amplitude, zero-action from kicked nominal pose on Genesis must (a) show horizontal projected-gravity clearly above clean (~≥0.05), and (b) not terminate/tip within the first 2 control steps. If 15° fails (b), drop it; if 5° fails (a), raise the floor. Commit the final tuple with the calibration evidence in the commit message.

---

### Task 1: Zero-action tip calibration (Genesis) → lock amplitudes

**Files:**
- Create: `tools/eval/calibrate_root_kick.py`
- Modify (after run): will update constants in Task 2’s `margin_eval.py` (or edit constants file in this task if Task 2 already landed)

- [ ] **Step 1: Write the calibration CLI**

```python
# tools/eval/calibrate_root_kick.py
"""Genesis zero-action tip calibration for margin root-kick amplitudes.

Does NOT train. Spawns soma23 at default pose, applies a root pitch/roll kick
via COMMON ResetState (xyzw), steps with zero action, logs projected-gravity
horizontal norm and tip/terminate proxy.

Usage:
  source .venv_wsl/bin/activate
  export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
  python -m tools.eval.calibrate_root_kick --amplitudes-deg 5,10,15 --max-steps 120
"""
from __future__ import annotations

import argparse
import math

import torch
from protomotions.utils.rotations import quat_from_angle_axis, quat_mul, quat_rotate_inverse
from protomotions.simulator.base_simulator.simulator_state import ResetState, StateConversion

from knockout.eval.harness import GenesisEvalSession


def _kick_quat(axis: str, amplitude_deg: float, device: torch.device) -> torch.Tensor:
    angle = torch.tensor([math.radians(amplitude_deg)], device=device)
    if axis == "pitch":
        ax = torch.tensor([[0.0, 1.0, 0.0]], device=device)
    elif axis == "roll":
        ax = torch.tensor([[1.0, 0.0, 0.0]], device=device)
    else:
        raise ValueError(f"axis must be pitch|roll, got {axis!r}")
    return quat_from_angle_axis(angle, ax, w_last=True)


def _horizontal_pg(root_rot_xyzw: torch.Tensor) -> float:
    g = torch.tensor([[0.0, 0.0, -1.0]], device=root_rot_xyzw.device, dtype=root_rot_xyzw.dtype)
    pg = quat_rotate_inverse(root_rot_xyzw, g, w_last=True)
    return float(pg[0, :2].norm().item())


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--amplitudes-deg", default="5,10,15")
    p.add_argument("--max-steps", type=int, default=120)
    args = p.parse_args()
    amps = [float(x) for x in args.amplitudes_deg.split(",")]

    # Same MotionLib as the idle short probe — required by GenesisEvalSession.
    motion_file = "runs/stand_probe/idle_loop_v1/stand_motion.pt"
    session = GenesisEvalSession(motion_file=motion_file, device="cuda", motion_id=0)
    session.setup()
    try:
        env = session.env
        device = session.device
        num_dofs = session.kinematic_info.num_dofs
        env_ids = torch.tensor([0], device=device, dtype=torch.long)
        default_dof = env.robot_config.default_dof_pos.to(device).view(1, -1)
        if default_dof.shape[-1] != num_dofs:
            default_dof = torch.zeros(1, num_dofs, device=device)
        # Action width = policy DOF count (same as num_dofs for soma23).
        act_dim = num_dofs

        for axis in ("pitch", "roll"):
            for amp in amps:
                identity = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=device)
                kicked = quat_mul(_kick_quat(axis, amp, device), identity, w_last=True)
                root_pos = torch.tensor(
                    [[0.0, 0.0, env.robot_config.default_root_height]], device=device
                )
                reset_state = ResetState(
                    root_pos=root_pos,
                    root_rot=kicked,
                    root_vel=torch.zeros(1, 3, device=device),
                    root_ang_vel=torch.zeros(1, 3, device=device),
                    dof_pos=default_dof,
                    dof_vel=torch.zeros(1, num_dofs, device=device),
                    state_conversion=StateConversion.COMMON,
                )
                env.simulator.reset_envs(reset_state, None, env_ids)
                pg0 = _horizontal_pg(env.simulator.get_root_state().root_rot)
                tip_step = None
                for t in range(args.max_steps):
                    zeros = torch.zeros(1, act_dim, device=device)
                    env.step(zeros)
                    pg = _horizontal_pg(env.simulator.get_root_state().root_rot)
                    height = float(env.simulator.get_root_state().root_pos[0, 2].item())
                    if tip_step is None and (
                        pg > 0.7 or height < env.robot_config.default_root_height * 0.5
                    ):
                        tip_step = t
                        break
                print(
                    f"axis={axis} amp_deg={amp} pg0={pg0:.4f} tip_step={tip_step} "
                    f"ok_visible={pg0 >= 0.05} ok_not_instant={tip_step is None or tip_step >= 2}"
                )
    finally:
        session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

If `GenesisEvalSession` construction requires `motion_file`, pass `runs/stand_probe/idle_loop_v1/stand_motion.pt` (same as v2). If `env.step(zeros)` action dim mismatches, use the harness’s established zero-action pattern from any remaining Stage-1 notes or `env.simulator` hold — adjust to the smallest change that steps physics; do not invent a new robot config.

- [ ] **Step 2: Run calibration on GPU**

```bash
source .venv_wsl/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
python -m tools.eval.calibrate_root_kick --amplitudes-deg 5,10,15 --max-steps 120
```

Expected: one line per axis×amp with `ok_visible` / `ok_not_instant`. Choose the largest subset of `{5,10,15}` where both flags are true for **both** pitch and roll. If the CLI needs a small harness fix to run, fix it in the same commit as the CLI.

- [ ] **Step 3: Record the locked tuple**

Write the chosen tuple into the commit message and into `MARGIN_ROOT_KICK_DEG` when Task 2 lands (e.g. `(5.0, 10.0)` if 15 fails). Do not invent a success threshold from these numbers.

- [ ] **Step 4: Commit**

```bash
git add tools/eval/calibrate_root_kick.py
git commit -m "feat: calibrate root-kick amplitudes for margin eval

Locked MARGIN_ROOT_KICK_DEG=<tuple> from Genesis zero-action tip lines
(pg0 / tip_step evidence in this message)."
```

---

### Task 2: CPU library — schedule, kick quat, report JSON (TDD)

**Files:**
- Create: `knockout/eval/margin_eval.py`
- Test: `tests/eval/test_margin_eval.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/eval/test_margin_eval.py
import json
import math
from pathlib import Path

import pytest
import torch

from knockout.eval.margin_eval import (
    MARGIN_AXES,
    MARGIN_ROOT_KICK_DEG,
    build_schedule,
    default_margin_out_dir,
    kick_quat_xyzw,
    projected_gravity_horizontal,
    write_margin_report,
)


def test_build_schedule_names_axis_sign_amp():
    # Use whatever constants are locked; structure must hold
    sched = build_schedule(amplitudes_deg=(5.0,), axes=("pitch", "roll"))
    names = [c.name for c in sched]
    assert names == ["pitch_+5", "pitch_-5", "roll_+5", "roll_-5"]
    assert all(c.amplitude_deg == 5.0 for c in sched)


def test_kick_quat_pitch_increases_pg_horizontal():
    device = torch.device("cpu")
    identity = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    kicked = kick_quat_xyzw("pitch", 30.0, device=device)
    assert kicked.shape == (1, 4)
    composed = torch.nn.functional.normalize(
        # quat_mul imported inside helper — kick_quat returns the kick only;
        # compose here to mirror runtime
        __import__("protomotions.utils.rotations", fromlist=["quat_mul"]).quat_mul(
            kicked, identity, w_last=True
        ),
        dim=-1,
    )
    pg = projected_gravity_horizontal(composed)
    assert pg > 0.4  # sin(30°) ≈ 0.5


def test_write_margin_report_round_trip(tmp_path: Path):
    out = tmp_path / "margin_report.json"
    payload = write_margin_report(
        out,
        checkpoint="/c/last.ckpt",
        simulator="genesis",
        gate_profile="stand_readiness_v1",
        compare_to_gt_error_m=0.45,
        clean={"eval/gt_error/mean": 0.057, "eval/success_rate": 1.0},
        conditions=[
            {
                "name": "pitch_+5",
                "axis": "pitch",
                "amplitude_deg": 5.0,
                "metrics": {"eval/gt_error/mean": 0.08, "eval/success_rate": 1.0},
                "delta_gt_error_vs_clean": 0.023,
                "pg_horizontal_after_kick": 0.09,
            }
        ],
        worst_condition="pitch_+5",
        human_notes=None,
    )
    loaded = json.loads(out.read_text())
    assert "passed" not in loaded
    assert loaded["worst_condition"] == "pitch_+5"
    assert loaded["conditions"][0]["delta_gt_error_vs_clean"] == pytest.approx(0.023)
    assert payload == loaded


def test_default_margin_out_dir(tmp_path: Path):
    ckpt = tmp_path / "stand_short_probe_idle_loop_v2" / "last.ckpt"
    ckpt.parent.mkdir()
    ckpt.write_text("x")
    out = default_margin_out_dir(ckpt, eval_root=tmp_path / "eval")
    assert out == tmp_path / "eval" / "stand_short_probe_idle_loop_v2" / "margin"
```

- [ ] **Step 2: Run tests — expect FAIL**

```bash
source .venv_wsl/bin/activate && python -m pytest tests/eval/test_margin_eval.py -v
```

Expected: `ModuleNotFoundError` / import error for `knockout.eval.margin_eval`.

- [ ] **Step 3: Minimal implementation**

```python
# knockout/eval/margin_eval.py
"""Root-orientation margin eval for Mimic checkpoints (report-only)."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from protomotions.simulator.base_simulator.simulator_state import ResetState, StateConversion
from protomotions.utils.rotations import (
    quat_from_angle_axis,
    quat_mul,
    quat_rotate_inverse,
)

# Locked by Task 1 calibration — replace tuple if calibration dropped an amp.
MARGIN_ROOT_KICK_DEG: tuple[float, ...] = (5.0, 10.0, 15.0)
MARGIN_AXES: tuple[str, ...] = ("pitch", "roll")
DEFAULT_MARGIN_CHECKPOINT = Path("runs/stand_short_probe_idle_loop_v2/last.ckpt")


@dataclass(frozen=True)
class KickCondition:
    name: str
    axis: str  # "pitch" | "roll"
    amplitude_deg: float  # signed


def build_schedule(
    amplitudes_deg: Sequence[float] | None = None,
    axes: Sequence[str] | None = None,
) -> list[KickCondition]:
    amps = tuple(amplitudes_deg) if amplitudes_deg is not None else MARGIN_ROOT_KICK_DEG
    ax = tuple(axes) if axes is not None else MARGIN_AXES
    out: list[KickCondition] = []
    for axis in ax:
        if axis not in ("pitch", "roll"):
            raise ValueError(f"unsupported axis {axis!r}")
        for amp in amps:
            for sign, tag in ((1.0, "+"), (-1.0, "-")):
                signed = sign * float(amp)
                # name uses absolute amp with sign tag
                out.append(
                    KickCondition(
                        name=f"{axis}_{tag}{int(amp) if float(amp).is_integer() else amp}",
                        axis=axis,
                        amplitude_deg=signed,
                    )
                )
    return out


def kick_quat_xyzw(
    axis: str, amplitude_deg: float, *, device: torch.device | str = "cpu"
) -> torch.Tensor:
    """Signed amplitude: positive pitch = +world-Y rotation (xyzw, w_last)."""
    device = torch.device(device)
    angle = torch.tensor([math.radians(amplitude_deg)], device=device)
    if axis == "pitch":
        ax = torch.tensor([[0.0, 1.0, 0.0]], device=device)
    elif axis == "roll":
        ax = torch.tensor([[1.0, 0.0, 0.0]], device=device)
    else:
        raise ValueError(f"axis must be pitch|roll, got {axis!r}")
    return quat_from_angle_axis(angle, ax, w_last=True)


def projected_gravity_horizontal(root_rot_xyzw: torch.Tensor) -> float:
    g = torch.tensor(
        [[0.0, 0.0, -1.0]], device=root_rot_xyzw.device, dtype=root_rot_xyzw.dtype
    )
    pg = quat_rotate_inverse(root_rot_xyzw, g, w_last=True)
    return float(pg[..., :2].norm(dim=-1).mean().item())


def apply_root_orientation_kick(env, env_ids: torch.Tensor, condition: KickCondition) -> float:
    """After env.reset: kick COMMON root_rot; return pg horizontal after kick."""
    root = env.simulator.get_root_state(env_ids)
    dof = env.simulator.get_dof_state(env_ids)
    kick = kick_quat_xyzw(condition.axis, condition.amplitude_deg, device=env.device)
    # World-frame kick applied on the left: kick ⊗ root
    new_rot = quat_mul(kick.expand(root.root_rot.shape[0], -1), root.root_rot, w_last=True)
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


def default_margin_out_dir(checkpoint: Path, eval_root: Path | None = None) -> Path:
    run_id = checkpoint.resolve().parent.name
    root = eval_root if eval_root is not None else Path("runs/eval")
    return root / run_id / "margin"


def write_margin_report(
    out: Path,
    *,
    checkpoint: str,
    simulator: str,
    gate_profile: str,
    compare_to_gt_error_m: float,
    clean: dict[str, float],
    conditions: list[dict[str, Any]],
    worst_condition: str | None,
    human_notes: str | None,
) -> dict[str, Any]:
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint": checkpoint,
        "simulator": simulator,
        "gate_profile": gate_profile,
        "compare_to_gt_error_m": float(compare_to_gt_error_m),
        "clean": {k: float(v) for k, v in clean.items()},
        "conditions": conditions,
        "worst_condition": worst_condition,
        "human_notes": human_notes,
    }
    out.write_text(json.dumps(payload, indent=2))
    return payload
```

Fix `test_kick_quat_pitch_increases_pg_horizontal` if the helper API differs — keep one test that proves 30° pitch yields horizontal PG ≫ 0.

- [ ] **Step 4: Run tests — expect PASS**

```bash
source .venv_wsl/bin/activate && python -m pytest tests/eval/test_margin_eval.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add knockout/eval/margin_eval.py tests/eval/test_margin_eval.py
git commit -m "feat: margin_eval schedule, kick quat, report JSON"
```

---

### Task 3: Orchestration — clean + kicked MimicEvaluator passes

**Files:**
- Modify: `knockout/eval/margin_eval.py`
- Test: `tests/eval/test_margin_eval.py` (add CPU test for schedule override + worst-condition picker; mock-free)

- [ ] **Step 1: Add failing unit test for worst-condition picker**

```python
def test_pick_worst_condition_by_gt_error():
    from knockout.eval.margin_eval import pick_worst_condition

    conditions = [
        {"name": "a", "metrics": {"eval/gt_error/mean": 0.1}},
        {"name": "b", "metrics": {"eval/gt_error/mean": 0.4}},
        {"name": "c", "metrics": {"eval/gt_error/mean": 0.2}},
    ]
    assert pick_worst_condition(conditions) == "b"
```

- [ ] **Step 2: Run — expect FAIL** (`pick_worst_condition` missing)

- [ ] **Step 3: Implement `pick_worst_condition` + `run_margin_eval`**

Append to `knockout/eval/margin_eval.py`:

```python
def pick_worst_condition(conditions: list[dict[str, Any]]) -> str | None:
    if not conditions:
        return None
    return max(
        conditions,
        key=lambda c: float(c["metrics"]["eval/gt_error/mean"]),
    )["name"]


def _metric_subset(evaluation_log: dict) -> dict[str, float]:
    keys = (
        "eval/gt_error/mean",
        "eval/gt_error/max",
        "eval/gt_error/min",
        "eval/gr_error/mean",
        "eval/max_joint_error/mean",
        "eval/success_rate",
    )
    return {k: float(evaluation_log[k]) for k in keys if k in evaluation_log}


def run_margin_eval(
    agent,
    *,
    schedule: list[KickCondition] | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Clean MimicEvaluator pass, then one kicked pass per schedule entry.

    Kick is injected by wrapping ``env.reset`` so the evaluator's first obs
    already reflects the COMMON-API root orientation kick.
    """
    from knockout.eval.checkpoint_eval import run_full_eval

    env = agent.env
    conditions_sched = schedule if schedule is not None else build_schedule()

    clean_log, _, _ = run_full_eval(agent)
    clean = _metric_subset(clean_log)

    results: list[dict[str, Any]] = []
    original_reset = env.reset

    for cond in conditions_sched:
        pg_after = {"value": None}

        def reset_with_kick(*args, _cond=cond, **kwargs):
            obs, info = original_reset(*args, **kwargs)
            env_ids = args[0] if args else torch.arange(env.num_envs, device=env.device)
            if not isinstance(env_ids, torch.Tensor):
                env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
            pg_after["value"] = apply_root_orientation_kick(env, env_ids, _cond)
            # Refresh observations after simulator write
            obs = env.compute_observations() if hasattr(env, "compute_observations") else env.get_obs()
            return obs, info

        env.reset = reset_with_kick
        try:
            kicked_log, _, _ = run_full_eval(agent)
        finally:
            env.reset = original_reset

        metrics = _metric_subset(kicked_log)
        delta = metrics.get("eval/gt_error/mean", float("nan")) - clean.get(
            "eval/gt_error/mean", float("nan")
        )
        results.append(
            {
                "name": cond.name,
                "axis": cond.axis,
                "amplitude_deg": cond.amplitude_deg,
                "metrics": metrics,
                "delta_gt_error_vs_clean": float(delta),
                "pg_horizontal_after_kick": pg_after["value"],
            }
        )

    return clean, results
```

If `compute_observations()` signature requires `env_ids` / context, match the call site used inside `env.reset`’s return path (`get_obs()` is the safer default — prefer whatever `env.reset` itself returns after `simulator.reset_envs`). Smoke in Task 5 will confirm; if kicked metrics equal clean, treat as a bug (kick not visible to obs) and fix before proceeding.

- [ ] **Step 4: pytest PASS** for new unit test + prior tests.

- [ ] **Step 5: Commit**

```bash
git add knockout/eval/margin_eval.py tests/eval/test_margin_eval.py
git commit -m "feat: run_margin_eval clean+kicked MimicEvaluator orchestration"
```

---

### Task 4: CLI `tools/eval/eval_margin.py`

**Files:**
- Create: `tools/eval/eval_margin.py`

- [ ] **Step 1: Implement CLI**

```python
# tools/eval/eval_margin.py
"""CLI: clean vs root-orientation-kick margin report for a Mimic checkpoint."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from configs.experiment.mimic_stand import GATE_PROFILE
from knockout.eval.checkpoint_eval import load_inference_agent, shutdown_env
from knockout.eval.gate_profiles import get_profile
from knockout.eval.margin_eval import (
    DEFAULT_MARGIN_CHECKPOINT,
    build_schedule,
    default_margin_out_dir,
    pick_worst_condition,
    run_margin_eval,
    write_margin_report,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Root-orientation margin eval (report-only).")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_MARGIN_CHECKPOINT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--simulator", default="genesis")
    parser.add_argument("--motion-file", default=None)
    parser.add_argument(
        "--amplitudes-deg",
        default=None,
        help="Comma list override of MARGIN_ROOT_KICK_DEG (calibration / debug only).",
    )
    parser.add_argument("--render-worst", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or default_margin_out_dir(args.checkpoint)
    out_dir.mkdir(parents=True, exist_ok=True)

    amps = None
    if args.amplitudes_deg:
        amps = tuple(float(x) for x in args.amplitudes_deg.split(","))
    schedule = build_schedule(amplitudes_deg=amps)

    agent, env, _fabric = load_inference_agent(
        args.checkpoint,
        simulator=args.simulator,
        num_envs=1,
        motion_file=args.motion_file,
        headless=True,
    )
    try:
        clean, conditions = run_margin_eval(agent, schedule=schedule)
        worst = pick_worst_condition(conditions)
        write_margin_report(
            out_dir / "margin_report.json",
            checkpoint=str(args.checkpoint.resolve()),
            simulator=args.simulator,
            gate_profile=GATE_PROFILE,
            compare_to_gt_error_m=get_profile(GATE_PROFILE).tracking_offbaseline_gt_error_max,
            clean=clean,
            conditions=conditions,
            worst_condition=worst,
            human_notes=None,
        )
        print(f"wrote {out_dir / 'margin_report.json'}")
        print(f"  clean gt_error={clean.get('eval/gt_error/mean')} success={clean.get('eval/success_rate')}")
        print(f"  worst={worst}")
        for c in conditions:
            m = c["metrics"]
            print(
                f"  {c['name']}: gt_error={m.get('eval/gt_error/mean')} "
                f"delta={c['delta_gt_error_vs_clean']:.4f} success={m.get('eval/success_rate')}"
            )

        if args.render_worst and worst is not None:
            # Task 5 implements render path; stub message if called early
            from knockout.eval.margin_eval import render_worst_condition

            render_worst_condition(
                agent,
                schedule=schedule,
                worst_name=worst,
                out_dir=out_dir / "visual",
                max_steps=args.max_steps,
            )
    finally:
        shutdown_env(env)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

Defer `render_worst_condition` to Task 5 — if Task 4 is committed before Task 5, gate `--render-worst` behind an import that raises `NotImplementedError` with a clear message, or implement Task 4 without the flag and add the flag in Task 5. Prefer: Task 4 ships without `--render-worst`; Task 5 adds it.

Simplified Task 4 CLI: omit `--render-worst` until Task 5.

- [ ] **Step 2: Commit**

```bash
git add tools/eval/eval_margin.py
git commit -m "feat: eval_margin CLI for root-kick margin report"
```

---

### Task 5: Optional worst-case visual + Genesis smoke on v2

**Files:**
- Modify: `knockout/eval/margin_eval.py` (add `render_worst_condition`)
- Modify: `tools/eval/eval_margin.py` (add `--render-worst`)
- Modify: `docs/eval-gates-catalog.md`

- [ ] **Step 1: Implement `render_worst_condition`**

Reuse `record_mean_action_poses` pattern but wrap reset with the worst kick (same as orchestration). Then call existing `render_front_and_side` after `round_trip_matches_genesis` exactly as `tools/eval/render_policy.py` does.

```python
def render_worst_condition(agent, *, schedule, worst_name, out_dir: Path, max_steps: int | None):
    from knockout.eval.checkpoint_eval import record_mean_action_poses
    from knockout.eval.harness import GenesisEvalSession, mjcf_path_from_robot_config
    from knockout.eval.render import load_mujoco_oracle, render_front_and_side, round_trip_matches_genesis

    cond = next(c for c in schedule if c.name == worst_name)
    env = agent.env
    original_reset = env.reset

    def reset_with_kick(*args, **kwargs):
        obs, info = original_reset(*args, **kwargs)
        env_ids = args[0] if args else torch.arange(env.num_envs, device=env.device)
        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
        apply_root_orientation_kick(env, env_ids, cond)
        obs = env.get_obs()
        return obs, info

    if max_steps is None:
        max_steps = int(getattr(agent.evaluator.config, "max_eval_steps", 600))

    # Round-trip once (same as render_policy) using motion file from agent env
    motion_file = agent.env.motion_lib.motion_file  # or resolved path attribute — match render_policy
    session = GenesisEvalSession(motion_file=motion_file, device="cuda", motion_id=0)
    session.setup()
    try:
        model, data = load_mujoco_oracle(mjcf_path_from_robot_config(session.env.robot_config))
        rt = round_trip_matches_genesis(session, model, data)
        if not rt.passed:
            raise RuntimeError(f"round_trip_matches_genesis failed: {rt.evidence}")
    finally:
        session.close()

    env.reset = reset_with_kick
    try:
        traj = record_mean_action_poses(agent, max_steps=max_steps)
    finally:
        env.reset = original_reset

    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = render_front_and_side(
        model, data, traj.root_pos, traj.root_rot, traj.dof_pos, out_dir=out_dir
    )
    (out_dir / "visual_meta.json").write_text(
        json.dumps(
            {"worst_condition": worst_name, "max_steps": max_steps, "outputs": {k: str(v) for k, v in outputs.items()}},
            indent=2,
        )
    )
    return outputs
```

Wire `--render-worst` on the CLI. Resolve `motion_file` the same way `render_policy.py` does if `motion_lib.motion_file` is not a public attribute.

- [ ] **Step 2: Catalog row**

Add under Post-training gates in `docs/eval-gates-catalog.md`:

| **Margin eval (root orientation)** | Recovery margin under fixed root pitch/roll kicks vs clean spawn | Report-only JSON (`margin_report.json`); compare-to 0.45 m printed, not a hard gate this cycle | After clean-spawn det eval PASSes (`tools/eval/eval_margin.py`) |

- [ ] **Step 3: Genesis smoke**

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
- Writes `runs/eval/stand_short_probe_idle_loop_v2/margin/margin_report.json`
- Clean `eval/gt_error/mean` ≈ 0.057 (± noise)
- At least one kicked condition has `pg_horizontal_after_kick` > clean lean
- If kick wiring is broken, kicked metrics ≈ clean → **STOP and fix** before ledger update
- Visual under `margin/visual/` when `--render-worst`

- [ ] **Step 4: Commit**

```bash
git add knockout/eval/margin_eval.py tools/eval/eval_margin.py docs/eval-gates-catalog.md
git commit -m "feat: margin worst-case visual + Genesis smoke path"
```

---

### Task 6: Human read + ledger Decisions (no new row)

**Files:**
- Modify: `docs/run-ledger.md` (v2 Decisions only)

- [ ] **Step 1: Read `margin_report.json`**

Classify using the spec tripwire (qualitative):

| Read | Action |
|---|---|
| Clear collapse (smallest kick → tip / gt_error ~1 m / success 0 while clean healthy) | Note path B tripwire **met** — do **not** implement path B in this plan; open a new path-B plan |
| Ambiguous / moderate delta | STOP — record numbers; optional numeric tripwire later |
| Healthy recovery (gt_error stays near clean / success holds across schedule) | STOP — Phase 2 still not claimed; optional later escalate to Proposal 3 |

- [ ] **Step 2: Append to v2 Decisions** (example text — replace with real numbers):

```markdown
- **Margin eval (path A):** `runs/eval/stand_short_probe_idle_loop_v2/margin/margin_report.json` — clean gt_error=<…>; worst=<name> gt_error=<…> (delta=<…>); compare-to 0.45 m. Human read: <collapse|ambiguous|healthy>. Path B train fallback: <not fired|tripwire met → new plan>. Visual: `margin/visual/` (if rendered).
```

- [ ] **Step 3: Commit**

```bash
git add docs/run-ledger.md
git commit -m "docs: record idle_loop_v2 margin eval artifacts in ledger"
```

---

## Spec coverage checklist

| Spec requirement | Task |
|---|---|
| Eval-first cycle (C); report-only | Tasks 3–6 |
| Root pitch/roll only (A) | Tasks 1–2 |
| Thin CLI on `checkpoint_eval` | Tasks 3–4 |
| Genesis asserted | Tasks 4–5 |
| Default v2 checkpoint | Task 4 |
| Named amplitude constants from calibration | Task 1 → Task 2 |
| `margin_report.json` shape, no `passed` | Task 2 |
| Optional worst visual | Task 5 |
| CPU tests schedule/kick/report | Task 2 |
| Genesis smoke | Task 5 |
| Ledger Decisions update, no new row | Task 6 |
| Path B / Proposal 2 / Proposal 3 not built | Explicit out-of-scope + Task 6 stop |

## Placeholder / consistency scan

- No TBD left for amplitudes: Task 1 locks `MARGIN_ROOT_KICK_DEG` before smoke.
- `KickCondition.amplitude_deg` is signed; schedule names use `+/-` tags — consistent across tests and orchestration.
- Path B deferred — not a hidden incomplete task.

---

## Exit criteria

1. `pytest tests/eval/test_margin_eval.py` PASS.
2. `eval_margin` on v2 writes `margin_report.json` with clean + full schedule.
3. Human classification recorded in ledger Decisions.
4. No claim of Phase 2 stand exit.
5. Path B / EV-gate / second-clip **not** implemented unless a follow-up plan is written after a clear collapse read.
