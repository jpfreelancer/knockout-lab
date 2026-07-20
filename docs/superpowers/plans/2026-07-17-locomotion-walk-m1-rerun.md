# Locomotion Walk M1 — Diagnosis + Budget Re-Run Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decide whether M1 walk tracking failed because the basin was un-reached (budget) or un-reachable (clip), then — only if the clip clears — fire one single-variable full-budget BeyondMimic re-run and gate it.

**Architecture:** Cheap no-train D1 first (ref-contact plausibility + open-loop BM-PD reachability on Genesis + anchor-band sanity). Extend the existing short-probe launcher with an `--epochs` override that does **not** mutate `SHORT_PROBE_EPOCHS`. If D1 clears the clip, launch `walk_ff_start_180_A237_M_v2` at 5,000 epochs (recipe verbatim), then run the same post-training gate ladder as M1. R2 (DR curriculum) is a hard stop for operator approval — not implemented in this plan.

**Tech Stack:** Python, PyTorch 2.5.0, ProtoMotions (pinned `d85bc21`, pristine), Genesis (`genesis-world==1.0.0`), MuJoCo (visual oracle only), pytest.

## Global Constraints

- **BeyondMimic recipe VERBATIM** — no reward coef/shape edits; no `alive`/uprightness/`lin_vel_z`/gait shaping (`CLAUDE.md`).
- **Do not raise `SHORT_PROBE_EPOCHS`** — it is the shared Stand/short-probe constant in `configs/experiment/probe_runtime.py`. Full-run budget enters only via launcher `--epochs` → `training_max_steps` in `resolved_configs.pt`.
- **Real backend is Genesis** for every physics/reachability/eval gate; assert backend. MuJoCo = visual oracle only.
- **Genesis sim params:** `fps=60, decimation=2, substeps=2` (soma23 default).
- **Config-wired discipline:** resume ignores `--overrides`; every budget change must land in `resolved_configs.pt` and be asserted.
- **False-green guard:** `eval/success_rate` and `info/episode_length` are **not** pass signals (anchor-height / survival). Gate on `eval/gt_error/mean` + visual.
- **Env activation:** `source .venv_wsl/bin/activate`. GPU: `LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH`. Headless MuJoCo: `MUJOCO_GL=osmesa`.
- **No edits under `third_party/ProtoMotions/`.**
- **Plan-altering findings:** STOP and surface — never silently remap, weaken a gate, or substitute a backend.

## Scope

**In this plan:** D1 diagnostic (Tasks 1–4) → full-run launcher (Task 5) → conditional R1 train + gates + ledger (Tasks 6–7).

**Out of this plan:**
- R2 DR/push warm-up curriculum (recipe deviation — surface for approval only if R1 tripwire fires).
- Phase-sampled gait-margin harness (parent design §5) — keep existing `reference_body` orientation-kick harness.
- M2 walk+run+turn repertoire.
- Reward / optimizer / `reset_noise` changes.

**Inputs already on disk (do not re-convert):**
- Motion: `runs/walk_probe/walk_ff_start_180_A237_M/walk_motion.pt` (167 frames; `gate_version=locomotion_readiness_v1`, `admission_passed=true`).
- Failed run: `runs/walk_short_probe_walk_ff_start_180_A237_M_v1/` (do not resume it for R1 — train from scratch).

**Decision rule (from design — execute literally):**

| Evidence | Verdict | Action |
|---|---|---|
| D1 floor ≈0.67 / topples, or contacts corrupt | H2 — clip un-reachable | Do **not** fire R1. Fix/re-curate clip; restart M1. |
| D1 clears → R1 `gt_error` cliff to <0.45 + visual walk, no skate | H1 — budget | Claim M1 scoped exit; ledger; proceed to M2 later. |
| D1 clears → R1 `gt_error` flat through 5,000 epochs | budget exonerated | **STOP** — no second same-scale run. Surface R2 for approval. |

**Tripwire:** exactly one properly-budgeted R1. No "one more run" at the same scale.

---

### File map

| File | Responsibility |
|---|---|
| `knockout/eval/checks/clip_kinematics.py` | Add ref-contact **plausibility** checks (alternate feet, non-empty stance). |
| `knockout/eval/reachability.py` | Open-loop BM-PD follow + metric aggregation (library). |
| `tools/eval/check_clip_reachability.py` | D1 CLI: contacts + PD-follow + anchor-band → JSON report. |
| `configs/experiment/probe_runtime.py` | `build_train_overrides(..., epochs=)` — optional epoch override; default stays `SHORT_PROBE_EPOCHS`. |
| `tools/train/launch_short_probe.py` | Add `--epochs`; assert resolved budget matches requested epochs. |
| `tests/eval/test_clip_kinematics.py` | Unit tests for contact plausibility. |
| `tests/eval/test_reachability.py` | Unit tests for BM action inverse + report shape (no Genesis). |
| `tests/train/test_probe_runtime.py` / `test_launch_short_probe.py` | Epoch-override math + CLI. |
| `runs/eval/walk_m1_reachability_diagnostic_2026-07-17/` | D1 artifacts (not a ledger row). |
| `runs/walk_ff_start_180_A237_M_v2/` | R1 train artifacts (if fired). |
| `docs/run-ledger.md` | R1 row + Decisions only (if R1 fired). |
| `docs/superpowers/specs/2026-07-17-…-diagnosis-design.md` | D1 findings write-back (not a ledger row). |

---

### Task 1: Reference-contact plausibility checks

**Files:**
- Modify: `knockout/eval/checks/clip_kinematics.py`
- Modify: `tests/eval/test_clip_kinematics.py`
- Uses: existing `reference_contacts_present`, foot body indices from `soma23` common naming

**Interfaces:**
- Consumes: `reference_contacts: Tensor | None` shaped `[T, num_bodies]`; `left_foot_indices: list[int]`; `right_foot_indices: list[int]`.
- Produces:
  - `reference_contacts_nonempty_stance(reference_contacts, left_foot_indices, right_foot_indices) -> CheckResult`
  - `reference_contacts_feet_alternate(reference_contacts, left_foot_indices, right_foot_indices, *, min_switches: int = 2) -> CheckResult`

- [ ] **Step 1: Write the failing tests**

Add to `tests/eval/test_clip_kinematics.py`:

```python
import torch
from knockout.eval.checks.clip_kinematics import (
    reference_contacts_nonempty_stance,
    reference_contacts_feet_alternate,
)


def _contacts(t: int, n_bodies: int, left: list[int], right: list[int], pattern: str) -> torch.Tensor:
    """pattern: 'L'/'R'/'B'/'N' per frame — left / right / both / none."""
    c = torch.zeros(t, n_bodies)
    for i, ch in enumerate(pattern):
        if ch in ("L", "B"):
            for j in left:
                c[i, j] = 1.0
        if ch in ("R", "B"):
            for j in right:
                c[i, j] = 1.0
    return c


def test_nonempty_stance_passes_when_any_foot_planted():
    left, right = [0], [1]
    c = _contacts(4, 2, left, right, "LRLR")
    r = reference_contacts_nonempty_stance(c, left, right)
    assert r.passed


def test_nonempty_stance_fails_when_all_airborne():
    left, right = [0], [1]
    c = _contacts(4, 2, left, right, "NNNN")
    r = reference_contacts_nonempty_stance(c, left, right)
    assert not r.passed


def test_feet_alternate_passes_on_walk_pattern():
    left, right = [0], [1]
    c = _contacts(8, 2, left, right, "LRLRLRLR")
    r = reference_contacts_feet_alternate(c, left, right, min_switches=2)
    assert r.passed
    assert r.evidence["stance_switches"] >= 2


def test_feet_alternate_fails_on_double_support_only():
    left, right = [0], [1]
    c = _contacts(8, 2, left, right, "BBBBBBBB")
    r = reference_contacts_feet_alternate(c, left, right, min_switches=2)
    assert not r.passed
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
source .venv_wsl/bin/activate
python -m pytest tests/eval/test_clip_kinematics.py::test_nonempty_stance_passes_when_any_foot_planted \
  tests/eval/test_clip_kinematics.py::test_nonempty_stance_fails_when_all_airborne \
  tests/eval/test_clip_kinematics.py::test_feet_alternate_passes_on_walk_pattern \
  tests/eval/test_clip_kinematics.py::test_feet_alternate_fails_on_double_support_only -v
```

Expected: FAIL with `ImportError` / `not defined`.

- [ ] **Step 3: Implement the checks**

Append to `knockout/eval/checks/clip_kinematics.py`:

```python
def _foot_group_contact(reference_contacts: torch.Tensor, indices: list[int]) -> torch.Tensor:
    """[T] bool — True if any body in the group is labeled in contact."""
    if not indices:
        return torch.zeros(reference_contacts.shape[0], dtype=torch.bool)
    return (reference_contacts[:, indices] > 0.5).any(dim=-1)


def reference_contacts_nonempty_stance(
    reference_contacts: torch.Tensor | None,
    left_foot_indices: list[int],
    right_foot_indices: list[int],
) -> CheckResult:
    """At least one frame has a planted left or right foot group."""
    if reference_contacts is None:
        return CheckResult(
            name="reference_contacts_nonempty_stance",
            passed=False,
            backend="none",
            evidence={"reason": "reference_contacts is None"},
            threshold={},
        )
    left = _foot_group_contact(reference_contacts, left_foot_indices)
    right = _foot_group_contact(reference_contacts, right_foot_indices)
    any_planted = bool((left | right).any())
    return CheckResult(
        name="reference_contacts_nonempty_stance",
        passed=any_planted,
        backend="none",
        evidence={
            "frames_with_left": int(left.sum().item()),
            "frames_with_right": int(right.sum().item()),
            "num_frames": int(reference_contacts.shape[0]),
        },
        threshold={},
    )


def reference_contacts_feet_alternate(
    reference_contacts: torch.Tensor | None,
    left_foot_indices: list[int],
    right_foot_indices: list[int],
    *,
    min_switches: int = 2,
) -> CheckResult:
    """Count exclusive-stance switches (L-only ↔ R-only). Double-support-only fails."""
    if reference_contacts is None:
        return CheckResult(
            name="reference_contacts_feet_alternate",
            passed=False,
            backend="none",
            evidence={"reason": "reference_contacts is None"},
            threshold={"min_switches": min_switches},
        )
    left = _foot_group_contact(reference_contacts, left_foot_indices)
    right = _foot_group_contact(reference_contacts, right_foot_indices)
    exclusive = torch.where(
        left & ~right,
        torch.tensor(1, device=reference_contacts.device),
        torch.where(
            right & ~left,
            torch.tensor(2, device=reference_contacts.device),
            torch.tensor(0, device=reference_contacts.device),
        ),
    )
    labeled = exclusive[exclusive > 0]
    switches = 0
    if labeled.numel() >= 2:
        switches = int((labeled[1:] != labeled[:-1]).sum().item())
    return CheckResult(
        name="reference_contacts_feet_alternate",
        passed=switches >= min_switches,
        backend="none",
        evidence={
            "stance_switches": switches,
            "exclusive_left_frames": int((exclusive == 1).sum().item()),
            "exclusive_right_frames": int((exclusive == 2).sum().item()),
        },
        threshold={"min_switches": min_switches},
    )
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/eval/test_clip_kinematics.py::test_nonempty_stance_passes_when_any_foot_planted \
  tests/eval/test_clip_kinematics.py::test_nonempty_stance_fails_when_all_airborne \
  tests/eval/test_clip_kinematics.py::test_feet_alternate_passes_on_walk_pattern \
  tests/eval/test_clip_kinematics.py::test_feet_alternate_fails_on_double_support_only -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add knockout/eval/checks/clip_kinematics.py tests/eval/test_clip_kinematics.py
git commit -m "feat(eval): ref-contact stance nonempty and feet-alternate checks"
```

---

### Task 2: BM action inverse + reachability report helpers (no Genesis)

**Files:**
- Create: `knockout/eval/reachability.py`
- Create: `tests/eval/test_reachability.py`

**Interfaces:**
- Consumes: `make_bm_pd_action_config(robot_cfg)` return dict (`pd_action_offset`, `action_scale`).
- Produces:
  - `bm_action_from_dof_targets(target_dof_pos, pd_action_offset, action_scale) -> Tensor`
  - `ReachabilityReport` dataclass + `reachability_verdict(mean_gt_error, max_anchor_height_error, *, gt_pass_max=0.45, fall_threshold=0.25) -> str` (`"followable"` | `"unreachable"`)

**WHY inverse formula:** `bm_pd_action` does `processed = offset + scale * action` (`action_functions.py`). Inverse is `(target - offset) / scale`. Use tensors from `make_bm_pd_action_config` — do **not** restate a local `0.25` factor (the vendored docstring mentions 0.25 but `make_bm_pd_action_config` sets `action_scale = effort_limit / stiffness` with no 0.25).

- [ ] **Step 1: Write the failing tests**

Create `tests/eval/test_reachability.py`:

```python
import torch
from configs.robot.soma23 import soma23_robot_config
from protomotions.envs.action import make_bm_pd_action_config
from knockout.eval.reachability import (
    bm_action_from_dof_targets,
    reachability_verdict,
)


def test_bm_action_inverse_roundtrips_through_bm_pd_action():
    robot_cfg = soma23_robot_config()
    cfg = make_bm_pd_action_config(robot_cfg)
    target = robot_cfg.default_dof_pos.clone() + 0.05
    action = bm_action_from_dof_targets(
        target, cfg["pd_action_offset"], cfg["action_scale"],
    )
    out = cfg["fn"](
        action.unsqueeze(0),
        cfg["pd_action_offset"],
        cfg["action_scale"],
        cfg["stiffness"],
        cfg["damping"],
    )["processed_action"][0]
    assert torch.allclose(out, target, atol=1e-5)


def test_reachability_verdict_followable():
    assert reachability_verdict(0.12, 0.05) == "followable"


def test_reachability_verdict_unreachable_high_gt():
    assert reachability_verdict(0.67, 0.05) == "unreachable"


def test_reachability_verdict_unreachable_fall():
    assert reachability_verdict(0.10, 0.30) == "unreachable"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python -m pytest tests/eval/test_reachability.py -v
```

Expected: FAIL — module missing.

- [ ] **Step 3: Implement helpers**

Create `knockout/eval/reachability.py`:

```python
"""Open-loop BeyondMimic PD reachability helpers.

Library only — Genesis stepping lives in tools/eval/check_clip_reachability.py.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor

GT_PASS_MAX_M = 0.45
ANCHOR_FALL_THRESHOLD_M = 0.25


def bm_action_from_dof_targets(
    target_dof_pos: Tensor,
    pd_action_offset: Tensor,
    action_scale: Tensor,
) -> Tensor:
    """Invert bm_pd_action: action = (target - offset) / scale."""
    return (target_dof_pos - pd_action_offset) / action_scale


def reachability_verdict(
    mean_gt_error: float,
    max_anchor_height_error: float,
    *,
    gt_pass_max: float = GT_PASS_MAX_M,
    fall_threshold: float = ANCHOR_FALL_THRESHOLD_M,
) -> str:
    """Design D1 read: followable iff mean gt ≪ gate and never falls."""
    if max_anchor_height_error > fall_threshold:
        return "unreachable"
    if mean_gt_error >= gt_pass_max:
        return "unreachable"
    return "followable"


@dataclass
class ReachabilityReport:
    motion_file: str
    num_frames: int
    steps_per_frame: int
    mean_gt_error: float
    max_gt_error: float
    mean_relative_body_pos: float
    max_anchor_height_error: float
    fell: bool
    verdict: str
    contacts: dict[str, Any]
    anchor_band: dict[str, Any]
    backend: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/eval/test_reachability.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add knockout/eval/reachability.py tests/eval/test_reachability.py
git commit -m "feat(eval): BM-PD action inverse and reachability verdict helpers"
```

---

### Task 3: D1 CLI — open-loop PD-follow on Genesis + contacts + anchor-band

**Files:**
- Create: `tools/eval/check_clip_reachability.py`
- Uses: `configs.experiment.mimic_walk`, `make_bm_pd_action_config`, tracking kernels, Task 1 checks, Task 2 helpers
- Mirror env construct: `tests/train/test_beyondmimic_soma23_genesis_construct.py`
- Snap pattern: `knockout/eval/harness.py::_set_kinematic_frame` (duplicated once in this CLI)

**Interfaces:**
- CLI: `python -m tools.eval.check_clip_reachability --motion-file PATH --out-dir PATH [--device cuda]`
- Writes: `out_dir/reachability_report.json`
- Asserts Genesis backend.
- Exit 0 = `followable`; exit 2 = `unreachable`.

**Diagnostic purity (does not change the training recipe):** after `mimic_walk.configure_robot_and_simulator`, set `simulator_cfg.domain_randomization = None` (same clean disable used by `mlp_bm_l2c2.apply_inference_overrides`) and zero `robot_cfg.reset_noise` fields so the open-loop floor is not polluted by RSI/DR/push. Set `env_cfg.motion_manager.init_start_prob = 1.0`.

**Scoring:** ProtoMotions COMMON body state is xyzw (`w_last=True` for relative kernels). `get_bodies_state()` returns COMMON. Score each frame against `MotionLib.get_motion_state_exact_frame` — do not trust MimicControl's internal clock for the metric.

- [ ] **Step 1: Implement the full CLI**

Create `tools/eval/check_clip_reachability.py`:

```python
"""D1: open-loop BeyondMimic PD reachability + ref-contact plausibility on Genesis."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from configs.experiment import mimic_walk
from configs.robot.soma23 import soma23_robot_config
from knockout.eval.checks.clip_kinematics import (
    reference_contacts_feet_alternate,
    reference_contacts_nonempty_stance,
    reference_contacts_present,
)
from knockout.eval.harness import GenesisEvalSession
from knockout.eval.reachability import (
    ANCHOR_FALL_THRESHOLD_M,
    ReachabilityReport,
    bm_action_from_dof_targets,
    reachability_verdict,
)
from knockout.protomotions_ext.genesis_runtime import ensure_genesis_integration
from protomotions.envs.action import make_bm_pd_action_config
from protomotions.envs.base_env.env import BaseEnv
from protomotions.envs.terminations.tracking import (
    anchor_height_error_value,
    mean_body_pos_error,
    relative_body_pos_max_error,
)
from protomotions.simulator.base_simulator.config import RobotNoiseConfig
from protomotions.simulator.base_simulator.simulator_state import ResetState
from protomotions.simulator.factory import simulator_config as build_simulator_config
from protomotions.simulator.genesis.simulator import GenesisSimulator
from protomotions.utils.component_builder import build_all_components


CONTROL_HZ = 60.0  # soma23: fps=60 / decimation=2 control rate


def _foot_indices(body_index: dict[str, int], robot_cfg) -> tuple[list[int], list[int]]:
    left_names = robot_cfg.common_naming_to_robot_body_names["all_left_foot_bodies"]
    right_names = robot_cfg.common_naming_to_robot_body_names["all_right_foot_bodies"]
    return [body_index[n] for n in left_names], [body_index[n] for n in right_names]


def _anchor_idx(body_index: dict[str, int], robot_cfg) -> int:
    name = robot_cfg.common_naming_to_robot_body_names["torso_body_name"][0]
    return body_index[name]


def _snap_to_frame(env: BaseEnv, motion_id: int, frame_id: int, device: str):
    """Exact-frame kinematic reset — same ResetState path as GenesisEvalSession._set_kinematic_frame."""
    ids = torch.tensor([motion_id], dtype=torch.long, device=device)
    frame_tensor = torch.tensor([frame_id], dtype=torch.long, device=device)
    ref_state = env.motion_lib.get_motion_state_exact_frame(ids, frame_tensor)
    ref_state.dof_vel *= 0
    ref_state.rigid_body_vel *= 0
    ref_state.rigid_body_ang_vel *= 0
    ref_reset_state = ResetState.from_robot_state(ref_state)

    env_ids = torch.arange(env.num_envs, dtype=torch.long, device=device)
    motion_time = env.motion_lib.motion_dt[motion_id] * frame_id
    ref_object_state = env.scene_lib.get_scene_pose(
        env_ids,
        motion_time.unsqueeze(0),
        env.config.ref_object_respawn_offset,
    )
    ref_object_state.root_vel = torch.zeros_like(ref_object_state.root_pos)
    ref_object_state.root_ang_vel = torch.zeros_like(ref_object_state.root_pos)

    offset = env.get_spawn_to_ref_pose_offset_with_terrain_height_correction(
        ref_reset_state.root_pos[:, None, :], env_ids
    ).squeeze(1)
    ref_reset_state.root_pos += offset
    if env.scene_lib.num_scenes() > 0:
        ref_object_state.root_pos += offset.unsqueeze(1)

    env.simulator.reset_envs(ref_reset_state, ref_object_state, env_ids)
    return ref_state


def run_contact_checks(motion_file: str, device: str) -> dict:
    session = GenesisEvalSession(
        motion_file=motion_file,
        device=device,
        gate_version="locomotion_readiness_v1",
        experiment_name="reachability_contacts",
        motion_id=0,
    )
    session.setup()
    try:
        replay = session.replay_motion(0)
        robot_cfg = soma23_robot_config()
        left, right = _foot_indices(session.body_index, robot_cfg)
        results = [
            reference_contacts_present(replay.reference_contacts),
            reference_contacts_nonempty_stance(replay.reference_contacts, left, right),
            reference_contacts_feet_alternate(replay.reference_contacts, left, right),
        ]
        return {
            r.name: {"passed": r.passed, "evidence": r.evidence, "threshold": r.threshold}
            for r in results
        }
    finally:
        session.close()


def mean_ref_anchor_height(motion_lib, anchor_idx: int, device: str) -> float:
    n_frames = int(motion_lib.motion_num_frames[0].item())
    zs: list[float] = []
    for t in range(n_frames):
        ref = motion_lib.get_motion_state_exact_frame(
            torch.zeros(1, dtype=torch.long, device=device),
            torch.tensor([t], device=device),
        )
        zs.append(float(ref.rigid_body_pos[0, anchor_idx, 2].item()))
    return sum(zs) / max(len(zs), 1)


def run_pd_follow(motion_file: str, device: str) -> dict:
    """Continuous open-loop BM-PD follow; returns metric aggregates + fell + anchor_band."""
    ensure_genesis_integration()
    args = argparse.Namespace(
        motion_file=motion_file, scenes_file=None, batch_size=32, training_max_steps=1024,
    )
    robot_cfg = soma23_robot_config()
    sim_cfg = build_simulator_config(
        "genesis", robot_cfg, headless=True, num_envs=1, experiment_name="reachability_pd",
    )
    mimic_walk.configure_robot_and_simulator(robot_cfg, sim_cfg, args)
    # Diagnostic purity — same disable used by BM inference overrides; not a training change.
    sim_cfg.domain_randomization = None
    robot_cfg.reset_noise = RobotNoiseConfig(
        dof_pos_noise=0.0,
        root_pos_noise=[0.0, 0.0, 0.0],
        root_rot_noise=[0.0, 0.0, 0.0],
        root_vel_noise=[0.0, 0.0, 0.0],
        root_ang_vel_noise=[0.0, 0.0, 0.0],
    )

    env_cfg = mimic_walk.env_config(robot_cfg, args)
    env_cfg.motion_manager.init_start_prob = 1.0
    terrain_cfg = mimic_walk.terrain_config(args)
    motion_lib_cfg = mimic_walk.motion_lib_config(args)
    scene_lib_cfg = mimic_walk.scene_lib_config(args)

    components = build_all_components(
        terrain_config=terrain_cfg,
        scene_lib_config=scene_lib_cfg,
        motion_lib_config=motion_lib_cfg,
        simulator_config=sim_cfg,
        robot_config=robot_cfg,
        device=device,
    )
    env = BaseEnv(
        config=env_cfg,
        robot_config=robot_cfg,
        device=device,
        terrain=components["terrain"],
        simulator=components["simulator"],
        scene_lib=components["scene_lib"],
        motion_lib=components["motion_lib"],
    )
    assert isinstance(env.simulator, GenesisSimulator), (
        f"backend must be Genesis, got {type(env.simulator).__name__}"
    )

    try:
        action_cfg = make_bm_pd_action_config(robot_cfg)
        body_index = {n: i for i, n in enumerate(robot_cfg.kinematic_info.body_names)}
        anchor = _anchor_idx(body_index, robot_cfg)
        motion_lib = env.motion_lib
        n_frames = int(motion_lib.motion_num_frames[0].item())
        motion_dt = float(motion_lib.motion_dt[0].item())
        steps_per_frame = max(1, int(round(motion_dt * CONTROL_HZ)))
        mean_ref_z = mean_ref_anchor_height(motion_lib, anchor, device)
        anchor_band = {
            "mean_ref_anchor_z_m": mean_ref_z,
            "fall_threshold_m": ANCHOR_FALL_THRESHOLD_M,
            "anchor_band_meaningful": mean_ref_z > 2 * ANCHOR_FALL_THRESHOLD_M,
            "torso_body_name": robot_cfg.common_naming_to_robot_body_names["torso_body_name"][0],
        }

        env.motion_manager._setup_fixed_motion_ids(
            torch.zeros(env.num_envs, dtype=torch.long, device=device)
        )
        env.reset()
        _snap_to_frame(env, motion_id=0, frame_id=0, device=device)

        offset = action_cfg["pd_action_offset"].to(device)
        scale = action_cfg["action_scale"].to(device)
        gt_errs: list[float] = []
        rel_errs: list[float] = []
        anchor_errs: list[float] = []
        fell = False

        for t in range(1, n_frames):
            ref = motion_lib.get_motion_state_exact_frame(
                torch.zeros(1, dtype=torch.long, device=device),
                torch.tensor([t], device=device),
            )
            action = bm_action_from_dof_targets(ref.dof_pos[0], offset, scale).unsqueeze(0)
            for _ in range(steps_per_frame):
                env.step(action)

            cur = env.simulator.get_bodies_state()
            cur_pos = cur.rigid_body_pos
            cur_rot = cur.rigid_body_rot
            gt = mean_body_pos_error(cur_pos, ref.rigid_body_pos)
            rel = relative_body_pos_max_error(
                cur_pos,
                ref.rigid_body_pos,
                cur_pos[:, anchor, :],
                cur_rot[:, anchor, :],
                ref.rigid_body_rot,
                anchor,
            )
            ah = anchor_height_error_value(cur_pos[:, anchor, :], ref.rigid_body_pos, anchor)
            gt_errs.append(float(gt[0].item()))
            rel_errs.append(float(rel[0].item()))
            ah_val = float(ah[0].item())
            anchor_errs.append(ah_val)
            if ah_val > ANCHOR_FALL_THRESHOLD_M:
                fell = True
                break

        return {
            "num_frames": n_frames,
            "steps_per_frame": steps_per_frame,
            "mean_gt_error": sum(gt_errs) / max(len(gt_errs), 1),
            "max_gt_error": max(gt_errs) if gt_errs else float("inf"),
            "mean_relative_body_pos": sum(rel_errs) / max(len(rel_errs), 1),
            "max_anchor_height_error": max(anchor_errs) if anchor_errs else float("inf"),
            "fell": fell,
            "anchor_band": anchor_band,
            "backend": "genesis",
        }
    finally:
        if hasattr(env, "close"):
            env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="D1 walk-clip reachability diagnostic")
    parser.add_argument("--motion-file", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    contacts = run_contact_checks(args.motion_file, args.device)
    contacts_ok = all(v["passed"] for v in contacts.values())
    pd = run_pd_follow(args.motion_file, args.device)

    verdict = (
        "unreachable"
        if not contacts_ok
        else reachability_verdict(pd["mean_gt_error"], pd["max_anchor_height_error"])
    )
    if pd["fell"]:
        verdict = "unreachable"

    report = ReachabilityReport(
        motion_file=str(Path(args.motion_file).resolve()),
        num_frames=pd["num_frames"],
        steps_per_frame=pd["steps_per_frame"],
        mean_gt_error=pd["mean_gt_error"],
        max_gt_error=pd["max_gt_error"],
        mean_relative_body_pos=pd["mean_relative_body_pos"],
        max_anchor_height_error=pd["max_anchor_height_error"],
        fell=pd["fell"],
        verdict=verdict,
        contacts=contacts,
        anchor_band=pd["anchor_band"],
        backend=pd["backend"],
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "reachability_report.json"
    out.write_text(json.dumps(report.to_dict(), indent=2))
    print(f"wrote {out}")
    print(
        f"verdict={report.verdict} mean_gt={report.mean_gt_error:.4f} "
        f"max_ah={report.max_anchor_height_error:.4f} fell={report.fell}"
    )
    return 0 if report.verdict == "followable" else 2


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Smoke-run help**

```bash
source .venv_wsl/bin/activate
python -m tools.eval.check_clip_reachability --help
```

Expected: shows `--motion-file`, `--out-dir`, `--device`.

- [ ] **Step 3: Commit**

```bash
git add tools/eval/check_clip_reachability.py
git commit -m "feat(eval): D1 open-loop BM-PD reachability CLI on Genesis"
```

---

### Task 4: Run D1 on the walk clip + write findings back to the design spec

**Files:**
- Produce: `runs/eval/walk_m1_reachability_diagnostic_2026-07-17/reachability_report.json`
- Modify: `docs/superpowers/specs/2026-07-17-locomotion-walk-m1-survival-without-tracking-diagnosis-design.md` (append a **D1 Results** section — not a ledger row)

- [ ] **Step 1: Run the diagnostic**

```bash
source .venv_wsl/bin/activate
LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH \
python -m tools.eval.check_clip_reachability \
  --motion-file runs/walk_probe/walk_ff_start_180_A237_M/walk_motion.pt \
  --out-dir runs/eval/walk_m1_reachability_diagnostic_2026-07-17 \
  --device cuda
```

Expected: writes `reachability_report.json`; exit 0 if `followable`, exit 2 if `unreachable`. Backend field = `"genesis"`.

- [ ] **Step 2: Apply the decision rule**

Read `verdict`, `mean_gt_error`, `fell`, and contact `passed` flags.

- If **unreachable** → **STOP**. Do not start Task 6. Append D1 Results to the design spec stating H2; next work is clip fix/re-curation (new plan). Still finish Task 5 (launcher) so the budget path is ready when a followable clip exists.
- If **followable** (`mean_gt_error` ≪ 0.45, `fell=false`, contacts pass) → proceed to Task 6 after Task 5.

- [ ] **Step 3: Write D1 Results into the design spec**

Append:

```markdown
## D1 Results (2026-07-17)

- Artifact: `runs/eval/walk_m1_reachability_diagnostic_2026-07-17/reachability_report.json`
- `mean_gt_error`: <value>
- `mean_relative_body_pos`: <value>
- `max_anchor_height_error`: <value>
- `fell`: <bool>
- Contacts: present / nonempty / alternate = <pass/fail>
- Anchor-band: mean_ref_Chest_z=<m>, threshold=0.25 (inherited, not tuned)
- **Verdict:** followable | unreachable
- **R1 authorization:** yes | no
```

- [ ] **Step 4: Commit spec write-back only**

```bash
git add docs/superpowers/specs/2026-07-17-locomotion-walk-m1-survival-without-tracking-diagnosis-design.md
git commit -m "docs: record walk M1 D1 reachability diagnostic results"
```

Do **not** commit the JSON under `runs/eval/` unless the repo already tracks eval JSON; prefer leaving artifacts on disk and cited by path.

---

### Task 5: Full-run `--epochs` on the short-probe launcher (keep `SHORT_PROBE_EPOCHS` fixed)

**Files:**
- Modify: `configs/experiment/probe_runtime.py`
- Modify: `tools/train/launch_short_probe.py`
- Modify: `tests/train/test_probe_runtime.py`
- Modify: `tests/train/test_launch_short_probe.py`

**Interfaces:**
- `build_train_overrides(num_envs, num_steps, world_size=1, epochs: int | None = None) -> list[str]`
  - `epochs is None` → `SHORT_PROBE_EPOCHS` (Stand/M1 short-probe unchanged).
- Launcher: `--epochs INT` optional; when set, pre- and post-launch `assert_exact_epochs(..., expected=args.epochs)`.

- [ ] **Step 1: Write the failing tests**

Extend `tests/train/test_probe_runtime.py`:

```python
def test_build_overrides_accepts_explicit_epochs():
    ov = rt.build_train_overrides(1024, 32, 1, epochs=5000)
    assert "agent.training_max_steps=163840000" in ov
    assert "agent.num_steps=32" in ov


def test_build_overrides_default_still_short_probe():
    ov = rt.build_train_overrides(1024, 32, 1)
    expected = rt.training_max_steps_for_epochs(rt.SHORT_PROBE_EPOCHS, 1024, 32, 1)
    assert f"agent.training_max_steps={expected}" in ov
```

Extend `tests/train/test_launch_short_probe.py`:

```python
import argparse
from tools.train.launch_short_probe import assert_exact_epochs


def test_assert_exact_epochs_5000():
    tms = 5000 * 1024 * 32
    assert_exact_epochs(tms, 1024, 32, 1, expected=5000)
```

- [ ] **Step 2: Run tests to verify new cases fail**

```bash
python -m pytest tests/train/test_probe_runtime.py::test_build_overrides_accepts_explicit_epochs -v
```

Expected: FAIL (`epochs` unexpected kwarg) until implemented.

- [ ] **Step 3: Implement**

In `configs/experiment/probe_runtime.py`, change `build_train_overrides` to:

```python
def build_train_overrides(
    num_envs: int,
    num_steps: int,
    world_size: int = 1,
    epochs: int | None = None,
) -> list[str]:
    resolved_epochs = SHORT_PROBE_EPOCHS if epochs is None else epochs
    training_max_steps = training_max_steps_for_epochs(
        resolved_epochs, num_envs, num_steps, world_size,
    )
    eval_every = min(_EVAL_METRICS_EVERY_CAP, resolved_epochs)
    return [
        f"agent.training_max_steps={training_max_steps}",
        f"agent.num_steps={num_steps}",
        f"agent.evaluator.eval_metrics_every={eval_every}",
    ]
```

In `tools/train/launch_short_probe.py`:

- Add `parser.add_argument("--epochs", type=int, default=None, help="Override probe epoch count; default = experiment SHORT_PROBE_EPOCHS. Does not mutate the shared constant.")`
- After loading experiment:

```python
epochs = args.epochs if args.epochs is not None else exp.SHORT_PROBE_EPOCHS
training_max_steps = exp.training_max_steps_for_epochs(
    epochs, args.num_envs, args.num_steps, args.world_size,
)
assert_exact_epochs(
    training_max_steps, args.num_envs, args.num_steps, args.world_size, epochs,
)
overrides = exp.build_train_overrides(
    args.num_envs, args.num_steps, args.world_size, epochs=epochs,
)
```

- Post-launch assert against the same `epochs` (not hard-coded `SHORT_PROBE_EPOCHS`).

- [ ] **Step 4: Run tests**

```bash
python -m pytest tests/train/test_probe_runtime.py tests/train/test_launch_short_probe.py -v
```

Expected: PASS. Confirm `SHORT_PROBE_EPOCHS` is still `500`.

- [ ] **Step 5: Commit**

```bash
git add configs/experiment/probe_runtime.py tools/train/launch_short_probe.py \
  tests/train/test_probe_runtime.py tests/train/test_launch_short_probe.py
git commit -m "feat(train): optional --epochs for full-run budget without raising SHORT_PROBE_EPOCHS"
```

---

### Task 6: R1 full-budget train (conditional on D1 `followable`)

**Files:**
- Uses: `tools/train/launch_short_probe.py`, `configs.experiment.mimic_walk`, walk motion from Task 4 inputs
- Produces: `runs/walk_ff_start_180_A237_M_v2/`

**Gate:** Do not start this task unless Task 4 verdict is `followable`. If not, mark this task cancelled in the plan checkboxes and stop.

**One attributable variable:** `epochs=5000` (`training_max_steps=163840000`). Recipe, clip, DR, push, RSI, L2C2, net, LR, `init_start_prob` unchanged.

**Compute:** ~12 h on the local RTX 4060 Ti at the observed ~70 min/500 epochs — run overnight **or** on cloud per design §Cloud-GPU. Local is authorized. Cloud is optional convenience, not a blocker.

- [ ] **Step 1: Pre-run regression gates**

```bash
source .venv_wsl/bin/activate
python -m pytest \
  tests/train/test_beyondmimic_soma23_wiring.py \
  tests/train/test_beyondmimic_soma23_genesis_construct.py \
  tests/train/test_mimic_walk_experiment.py \
  tests/train/test_probe_runtime.py -v
```

Expected: PASS. FAIL → STOP.

- [ ] **Step 2: Pre-launch smoke (few epochs) — confirm budget wiring**

```bash
LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH \
python -m tools.train.launch_short_probe \
  --motion-file runs/walk_probe/walk_ff_start_180_A237_M/walk_motion.pt \
  --experiment-module configs.experiment.mimic_walk \
  --experiment-name walk_ff_start_180_A237_M_v2_smoke \
  --epochs 2 \
  --num-envs 1024 \
  --num-steps 32 \
  --batch-size 16384 \
  --device cuda
```

Expected: run completes; `runs/walk_ff_start_180_A237_M_v2_smoke/resolved_configs.pt` has `training_max_steps == 2*1024*32 == 65536`. Then remove or keep the smoke dir — do not resume it for R1.

Verify:

```bash
python -c "
import torch
c=torch.load('runs/walk_ff_start_180_A237_M_v2_smoke/resolved_configs.pt', weights_only=False)
a=c.get('agent') or c.get('agent_config')
print(a.training_max_steps, a.num_steps)
assert a.training_max_steps == 65536
assert a.num_steps == 32
"
```

- [ ] **Step 3: Launch R1 from scratch**

```bash
LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH \
python -m tools.train.launch_short_probe \
  --motion-file runs/walk_probe/walk_ff_start_180_A237_M/walk_motion.pt \
  --experiment-module configs.experiment.mimic_walk \
  --experiment-name walk_ff_start_180_A237_M_v2 \
  --epochs 5000 \
  --num-envs 1024 \
  --num-steps 32 \
  --batch-size 16384 \
  --device cuda
```

Expected: ~5,000 epochs; exit 0; `resolved_configs.pt` asserts `training_max_steps=163840000` (post-launch assert in launcher). Motion digest in `motion.sha256` matches the walk clip.

**If interrupted:** resume only after confirming `resolved_configs.pt` still has `training_max_steps=163840000` (resume ignores CLI `--overrides`).

- [ ] **Step 4: Commit nothing from `runs/`** — training artifacts stay on disk. Optionally commit any tiny launcher bugfix discovered during smoke.

---

### Task 7: Post-training gates + ledger (R1 only)

**Files:**
- Produce under `runs/eval/walk_ff_start_180_A237_M_v2/`: `deterministic_eval.json`, `training_quality.json`, `margin/`, `visual/`
- Modify: `docs/run-ledger.md` (one row + Decisions)
- Optional lesson: `docs/lessons-learned.md` only if a **generic** reusable lesson emerges (no run IDs/paths/tuned values)

- [ ] **Step 1: Deterministic eval (deployable policy)**

```bash
source .venv_wsl/bin/activate
LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH \
python -m tools.eval.eval_checkpoint \
  --checkpoint runs/walk_ff_start_180_A237_M_v2/last.ckpt \
  --gate-profile locomotion_readiness_v1
```

Expected: writes `runs/eval/walk_ff_start_180_A237_M_v2/deterministic_eval.json`. Pass signal: `eval/gt_error/mean` **< 0.45**. Ignore `success_rate` as a pass signal.

- [ ] **Step 2: Training-quality (advisory)**

```bash
python -m tools.eval.check_training_quality \
  --run-dir runs/walk_ff_start_180_A237_M_v2 \
  --gate-profile locomotion_readiness_v1
```

Expected: `training_quality.json`. EV / σ-drift advisory; tracking judged against det-eval.

- [ ] **Step 3: Margin (existing orientation-kick harness)**

```bash
LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH \
python -m tools.eval.eval_margin \
  --checkpoint runs/walk_ff_start_180_A237_M_v2/last.ckpt \
  --gate-profile locomotion_readiness_v1
```

Expected: `margin/margin_report.json` with `kick_frame: reference_body`. Record the band; do not widen `reset_noise` in this plan (margin widen is a later single-variable run if tracking already passes).

- [ ] **Step 4: Visual gate (mandatory, human)**

```bash
MUJOCO_GL=osmesa \
python -m tools.eval.render_policy \
  --checkpoint runs/walk_ff_start_180_A237_M_v2/last.ckpt
```

If `render_policy` defaults `gate_version=stand_readiness_v1` and rejects the locomotion-admitted clip, pass the locomotion profile the same way M1 run 1 did post-hoc (check `--help` for a gate/motion flag; if missing, STOP and surface — do not weaken admission). Human reviews `visual/{front,side}.mp4`: natural walk, **no foot-skate**, tracks reference. Skating or in-place upright = FAIL even if `gt_error` is green.

- [ ] **Step 5: Apply tripwire + ledger**

| Outcome | Ledger verdict | Next |
|---|---|---|
| `gt_error` < 0.45 + visual PASS (no skate) | **SCOPED PASS** — M1 exit claimed | M2 plan later |
| `gt_error` flat / ≥ 0.45 through 5,000 epochs | **FAIL** — budget exonerated | **STOP**; surface R2 for approval; do not re-buy same-scale run |
| Tracking green but visual skate | **FAIL** | Diagnose contact/visual; no reward patch |

Append one row to `docs/run-ledger.md` for `walk_ff_start_180_A237_M_v2` plus a Decisions block citing Genesis artifacts (same shape as the `walk_short_probe_…_v1` entry).

- [ ] **Step 6: Commit ledger (and optional lessons)**

```bash
git add docs/run-ledger.md
# optionally: docs/lessons-learned.md
git commit -m "docs(ledger): walk M1 full-budget re-run walk_ff_start_180_A237_M_v2"
```

---

## Self-review (author checklist)

1. **Spec coverage:** D1 reachability + contacts + anchor-band → Tasks 1–4. R1 single-variable budget → Tasks 5–6. Post gates + false-green guard + ledger → Task 7. R2 / gait-margin / M2 / reward edits → explicitly out of scope. Cloud priced but local overnight authorized — not a blocker.
2. **Placeholder scan:** no TBD/TODO/stub fill-ins; Task 3 ships complete `_snap_to_frame` + `mean_ref_anchor_height`.
3. **Type consistency:** `build_train_overrides(..., epochs=)` / `--epochs` / `assert_exact_epochs(..., expected=epochs)` / `ReachabilityReport.verdict` / gate profile `locomotion_readiness_v1` / run name `walk_ff_start_180_A237_M_v2` consistent across tasks.
4. **`SHORT_PROBE_EPOCHS` untouched** as a mutated constant; only overridden per-launch.

---

## Execution handoff

Plan complete and saved to `docs/superpowers/plans/2026-07-17-locomotion-walk-m1-rerun.md`. Two execution options:

**1. Subagent-Driven (recommended)** — dispatch a fresh subagent per task, review between tasks

**2. Inline Execution** — execute tasks in this session using executing-plans, with checkpoints

Which approach?
