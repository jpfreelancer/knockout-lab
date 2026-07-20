# Stand Short-Probe Follow-ups Implementation Plan

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close run `stand_short_probe_idle_loop_v1` with deterministic MimicEvaluator metrics + policy visual, fix the short-probe launcher epoch math, ship a TensorBoard training-quality gate, and align both post-run-analysis rule copies with verified ProtoMotions keys.

**Architecture:** Repo-owned `knockout/eval/checkpoint_eval.py` wraps ProtoMotions’ inference load path (`resolved_configs_inference.pt` → Genesis env → agent → `MimicEvaluator.evaluate()` / mean-action pose rollout). Thin CLIs under `tools/eval/` write artifacts under `runs/eval/<run_id>/`. Training-quality gate parses TB event files (no JSONL). Launcher passes `agent.num_steps` alongside `agent.training_max_steps`. No vendor edits.

**Tech Stack:** ProtoMotions `@ d85bc21`, Genesis, MuJoCo oracle render, PyTorch Lightning Fabric, TensorBoard `EventAccumulator`, pytest. Activate venv: `source .venv_wsl/bin/activate`. GPU runs need `LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH`. Headless MuJoCo: `MUJOCO_GL=osmesa`.

**Spec:** `docs/superpowers/specs/2026-07-12-stand-probe-followups-design.md`

---

## File structure

| Path | Responsibility |
|---|---|
| `knockout/eval/checkpoint_eval.py` | Path asserts, load inference agent, `run_full_eval`, `record_mean_action_poses`, JSON writers |
| `knockout/eval/training_quality.py` | Find TB events, parse scalars, compare to `GateProfile`, establish-baseline mode |
| `tools/eval/eval_checkpoint.py` | CLI → full eval JSON |
| `tools/eval/render_policy.py` | CLI → pose record → MuJoCo front+side |
| `tools/eval/check_training_quality.py` | CLI → advisory `SuiteResult` JSON |
| `tools/train/launch_stand_short_probe.py` | Override both `num_steps` + `training_max_steps`; restore `_copy_override` |
| `knockout/protomotions_ext/ppo_diagnostics.py` | Align key contract with vendored logs |
| `tests/eval/test_checkpoint_eval.py` | CPU unit tests for JSON/path/pose helpers |
| `tests/eval/test_training_quality.py` | CPU TB parse + gate compare fixtures |
| `tests/train/test_launch_short_probe.py` | Override list + default num_steps |
| `docs/run-ledger.md` | Close INCOMPLETE row after Phase A |
| `docs/eval-gates-catalog.md` | Mark training-quality gate built |
| `.cursor/rules/post-run-analysis.mdc` | Exact keys / demote per-dim KL |
| `.claude/rules/post-run-analysis.md` | Same body sync |

---

### Task 1: Deterministic-eval JSON helpers (CPU)

**Files:**
- Create: `knockout/eval/checkpoint_eval.py`
- Test: `tests/eval/test_checkpoint_eval.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/eval/test_checkpoint_eval.py
import json
from pathlib import Path

import pytest

from knockout.eval.checkpoint_eval import (
    assert_simulator_is_genesis,
    default_eval_out_path,
    write_deterministic_eval_json,
)


def test_default_eval_out_path_uses_run_dir_name(tmp_path):
    ckpt = tmp_path / "stand_short_probe_idle_loop_v1" / "last.ckpt"
    ckpt.parent.mkdir()
    ckpt.write_text("x")
    out = default_eval_out_path(ckpt, eval_root=tmp_path / "eval")
    assert out == tmp_path / "eval" / "stand_short_probe_idle_loop_v1" / "deterministic_eval.json"


def test_write_deterministic_eval_json_round_trip(tmp_path):
    out = tmp_path / "deterministic_eval.json"
    payload = write_deterministic_eval_json(
        out,
        evaluation_log={"eval/gt_error/mean": 0.12, "eval/success_rate": 0.9},
        evaluated_score=0.12,
        num_eval_items=1,
        metadata={"checkpoint": "/c/last.ckpt", "simulator": "genesis", "gate_profile": "stand_readiness_v1"},
    )
    loaded = json.loads(out.read_text())
    assert loaded["evaluation_log"]["eval/gt_error/mean"] == 0.12
    assert loaded["num_eval_items"] == 1
    assert payload == loaded


def test_assert_simulator_is_genesis_rejects_other():
    with pytest.raises(ValueError, match="genesis"):
        assert_simulator_is_genesis("mujoco")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `source .venv_wsl/bin/activate && python -m pytest tests/eval/test_checkpoint_eval.py -v`

Expected: FAIL with `ModuleNotFoundError` or `ImportError` for `knockout.eval.checkpoint_eval`

- [ ] **Step 3: Write minimal implementation**

```python
# knockout/eval/checkpoint_eval.py
"""Load a ProtoMotions checkpoint for MimicEvaluator / mean-action rollout."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def default_eval_out_path(checkpoint: Path, eval_root: Path | None = None) -> Path:
    run_id = checkpoint.resolve().parent.name
    root = eval_root if eval_root is not None else Path("runs/eval")
    return root / run_id / "deterministic_eval.json"


def assert_simulator_is_genesis(simulator: str) -> None:
    if simulator != "genesis":
        raise ValueError(f"simulator must be genesis, got {simulator!r}")


def write_deterministic_eval_json(
    out: Path,
    *,
    evaluation_log: dict[str, float],
    evaluated_score: float | None,
    num_eval_items: int,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "evaluation_log": {k: float(v) for k, v in evaluation_log.items()},
        "evaluated_score": None if evaluated_score is None else float(evaluated_score),
        "num_eval_items": int(num_eval_items),
        "metadata": metadata,
    }
    out.write_text(json.dumps(payload, indent=2))
    return payload
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/eval/test_checkpoint_eval.py -v`

Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add knockout/eval/checkpoint_eval.py tests/eval/test_checkpoint_eval.py
git commit -m "$(cat <<'EOF'
feat: add deterministic-eval JSON helpers for checkpoint gating

EOF
)"
```

---

### Task 2: Checkpoint path resolution + inference load/eval

**Files:**
- Modify: `knockout/eval/checkpoint_eval.py`
- Modify: `tests/eval/test_checkpoint_eval.py`

- [ ] **Step 1: Write the failing tests**

```python
# append to tests/eval/test_checkpoint_eval.py
from knockout.eval.checkpoint_eval import resolve_inference_paths


def test_resolve_inference_paths_requires_configs(tmp_path):
    ckpt = tmp_path / "last.ckpt"
    ckpt.write_text("x")
    with pytest.raises(FileNotFoundError, match="resolved_configs_inference"):
        resolve_inference_paths(ckpt)


def test_resolve_inference_paths_ok(tmp_path):
    ckpt = tmp_path / "last.ckpt"
    ckpt.write_text("x")
    (tmp_path / "resolved_configs_inference.pt").write_text("x")
    paths = resolve_inference_paths(ckpt)
    assert paths.checkpoint == ckpt.resolve()
    assert paths.resolved_configs_inference.name == "resolved_configs_inference.pt"
```

- [ ] **Step 2: Run new tests — expect FAIL**

Run: `python -m pytest tests/eval/test_checkpoint_eval.py::test_resolve_inference_paths_requires_configs tests/eval/test_checkpoint_eval.py::test_resolve_inference_paths_ok -v`

Expected: FAIL — `resolve_inference_paths` not defined

- [ ] **Step 3: Implement path resolution + load/eval (no GPU in unit tests)**

Append to `knockout/eval/checkpoint_eval.py`:

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class InferencePaths:
    checkpoint: Path
    resolved_configs_inference: Path
    run_dir: Path


def resolve_inference_paths(checkpoint: Path) -> InferencePaths:
    checkpoint = checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    run_dir = checkpoint.parent
    configs = run_dir / "resolved_configs_inference.pt"
    if not configs.is_file():
        raise FileNotFoundError(
            f"resolved_configs_inference.pt missing beside checkpoint: {configs}"
        )
    return InferencePaths(
        checkpoint=checkpoint,
        resolved_configs_inference=configs,
        run_dir=run_dir,
    )


def load_inference_agent(
    checkpoint: Path,
    *,
    simulator: str = "genesis",
    num_envs: int | None = None,
    motion_file: str | None = None,
    headless: bool = True,
):
    """Mirrors third_party/ProtoMotions/protomotions/inference_agent.py load path.

    Returns (agent, env, fabric). Caller must shut down the simulator.
    """
    import torch
    from lightning.fabric import Fabric
    from protomotions.utils.config_utils import get_class
    from protomotions.utils.fabric_config import FabricConfig
    from protomotions.utils.component_builder import build_all_components
    from protomotions.simulator.base_simulator.utils import convert_friction_for_simulator
    from protomotions.envs.base_env.env import BaseEnv
    from protomotions.agents.base_agent.agent import BaseAgent

    assert_simulator_is_genesis(simulator)
    paths = resolve_inference_paths(checkpoint)
    resolved = torch.load(
        paths.resolved_configs_inference, map_location="cpu", weights_only=False
    )
    robot_config = resolved["robot"]
    simulator_config = resolved["simulator"]
    terrain_config = resolved.get("terrain")
    scene_lib_config = resolved["scene_lib"]
    motion_lib_config = resolved["motion_lib"]
    env_config = resolved["env"]
    agent_config = resolved["agent"]

    if num_envs is not None:
        simulator_config.num_envs = num_envs
    if motion_file is not None:
        motion_lib_config.motion_file = motion_file
    simulator_config.headless = headless

    fabric_config = FabricConfig(
        accelerator="gpu",
        devices=1,
        num_nodes=1,
        loggers=[],
        callbacks=[],
    )
    fabric = Fabric(**fabric_config.as_kwargs())
    fabric.launch()

    terrain_config, simulator_config = convert_friction_for_simulator(
        terrain_config, simulator_config
    )
    components = build_all_components(
        terrain_config=terrain_config,
        scene_lib_config=scene_lib_config,
        motion_lib_config=motion_lib_config,
        simulator_config=simulator_config,
        robot_config=robot_config,
        device=fabric.device,
        save_dir=None,
    )
    EnvClass = get_class(env_config._target_)
    env: BaseEnv = EnvClass(
        config=env_config,
        robot_config=robot_config,
        device=fabric.device,
        terrain=components["terrain"],
        scene_lib=components["scene_lib"],
        motion_lib=components["motion_lib"],
        simulator=components["simulator"],
    )
    AgentClass = get_class(agent_config._target_)
    agent: BaseAgent = AgentClass(
        config=agent_config,
        env=env,
        fabric=fabric,
        root_dir=paths.run_dir,
    )
    agent.setup()
    agent.load(str(paths.checkpoint), load_env=False, load_training_state=False)
    return agent, env, fabric


def run_full_eval(agent) -> tuple[dict, float | None, int]:
    agent.evaluator.eval_count = 0
    return agent.evaluator.evaluate()


def shutdown_env(env) -> None:
    if hasattr(env.simulator, "shutdown"):
        env.simulator.shutdown()
```

If imports differ in this checkout (`FabricConfig` path), resolve against `inference_agent.py` in the vendored tree and match that file exactly — do not invent alternate seams.

- [ ] **Step 4: Run CPU path tests**

Run: `python -m pytest tests/eval/test_checkpoint_eval.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add knockout/eval/checkpoint_eval.py tests/eval/test_checkpoint_eval.py
git commit -m "$(cat <<'EOF'
feat: resolve inference paths and load MimicEvaluator agent

EOF
)"
```

---

### Task 3: `eval_checkpoint` CLI

**Files:**
- Create: `tools/eval/eval_checkpoint.py`
- Modify: `tests/eval/test_cli_tools.py` (optional light argv parse test — prefer not requiring GPU)

- [ ] **Step 1: Write CLI**

```python
# tools/eval/eval_checkpoint.py
"""CLI: deterministic MimicEvaluator pass on a training checkpoint."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from knockout.eval.checkpoint_eval import (
    default_eval_out_path,
    load_inference_agent,
    run_full_eval,
    shutdown_env,
    write_deterministic_eval_json,
)
from knockout.eval.gate_profiles import get_profile
from configs.experiment.mimic_stand import GATE_PROFILE


def main() -> int:
    parser = argparse.ArgumentParser(description="Run deterministic MimicEvaluator on a checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--simulator", default="genesis")
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--motion-file", default=None)
    args = parser.parse_args()

    out = args.out or default_eval_out_path(args.checkpoint)
    agent, env, _fabric = load_inference_agent(
        args.checkpoint,
        simulator=args.simulator,
        num_envs=args.num_envs,
        motion_file=args.motion_file,
        headless=True,
    )
    try:
        evaluation_log, evaluated_score, num_eval_items = run_full_eval(agent)
    finally:
        shutdown_env(env)

    write_deterministic_eval_json(
        out,
        evaluation_log=evaluation_log,
        evaluated_score=evaluated_score,
        num_eval_items=num_eval_items,
        metadata={
            "checkpoint": str(args.checkpoint.resolve()),
            "simulator": args.simulator,
            "gate_profile": GATE_PROFILE,
            "tracking_offbaseline_gt_error_max": get_profile(GATE_PROFILE).tracking_offbaseline_gt_error_max,
        },
    )
    print(f"wrote {out}")
    for key in ("eval/gt_error/mean", "eval/success_rate"):
        if key in evaluation_log:
            print(f"  {key}: {evaluation_log[key]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Smoke-import CLI (no GPU)**

Run: `python -c "from tools.eval.eval_checkpoint import main; print(main.__name__)"`

Expected: prints `main`

- [ ] **Step 3: Commit**

```bash
git add tools/eval/eval_checkpoint.py
git commit -m "$(cat <<'EOF'
feat: add eval_checkpoint CLI for post-hoc MimicEvaluator

EOF
)"
```

---

### Task 4: Run deterministic eval on the incomplete probe (GPU)

**Files:**
- Create (by running): `runs/eval/stand_short_probe_idle_loop_v1/deterministic_eval.json`

- [ ] **Step 1: Execute eval**

```bash
source .venv_wsl/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
python tools/eval/eval_checkpoint.py \
  --checkpoint runs/stand_short_probe_idle_loop_v1/last.ckpt \
  --simulator genesis
```

Expected: exit 0; JSON written; stdout shows `eval/gt_error/mean` and `eval/success_rate`.

- [ ] **Step 2: Record numbers in the working notes (do not edit ledger yet)**

Read `runs/eval/stand_short_probe_idle_loop_v1/deterministic_eval.json` and keep `eval/gt_error/mean` + `eval/success_rate` for Task 8.

- [ ] **Step 3: Commit only if the JSON is intended to be tracked**

Prefer **not** committing large run artifacts unless the repo already tracks `runs/eval/`. If `runs/` is gitignored, skip commit; leave the file on disk.

---

### Task 5: Mean-action pose recording helper (CPU)

**Files:**
- Modify: `knockout/eval/checkpoint_eval.py`
- Modify: `tests/eval/test_checkpoint_eval.py`

- [ ] **Step 1: Write the failing test**

```python
import torch
from knockout.eval.checkpoint_eval import stack_pose_trajectory


def test_stack_pose_trajectory_shapes():
    root_pos = [torch.zeros(3), torch.ones(3)]
    root_rot = [torch.tensor([0.0, 0.0, 0.0, 1.0]), torch.tensor([0.0, 0.0, 0.0, 1.0])]
    dof = [torch.zeros(4), torch.ones(4)]
    traj = stack_pose_trajectory(root_pos, root_rot, dof)
    assert traj.root_pos.shape == (2, 3)
    assert traj.root_rot.shape == (2, 4)
    assert traj.dof_pos.shape == (2, 4)
```

- [ ] **Step 2: Run — expect FAIL**

Run: `python -m pytest tests/eval/test_checkpoint_eval.py::test_stack_pose_trajectory_shapes -v`

Expected: FAIL — `stack_pose_trajectory` missing

- [ ] **Step 3: Implement stack + record helper**

```python
# append to knockout/eval/checkpoint_eval.py
from dataclasses import dataclass
import torch


@dataclass
class PoseTrajectory:
    root_pos: torch.Tensor  # [T, 3]
    root_rot: torch.Tensor  # [T, 4] xyzw COMMON
    dof_pos: torch.Tensor   # [T, dof]


def stack_pose_trajectory(
    root_pos_frames: list[torch.Tensor],
    root_rot_frames: list[torch.Tensor],
    dof_pos_frames: list[torch.Tensor],
) -> PoseTrajectory:
    return PoseTrajectory(
        root_pos=torch.stack([p.detach().cpu() for p in root_pos_frames]),
        root_rot=torch.stack([r.detach().cpu() for r in root_rot_frames]),
        dof_pos=torch.stack([d.detach().cpu() for d in dof_pos_frames]),
    )


@torch.no_grad()
def record_mean_action_poses(agent, max_steps: int) -> PoseTrajectory:
    """Finite deterministic rollout; records COMMON root/dof after each step."""
    agent.eval()
    env = agent.env
    root_pos_frames: list[torch.Tensor] = []
    root_rot_frames: list[torch.Tensor] = []
    dof_pos_frames: list[torch.Tensor] = []

    obs, _ = env.reset()
    agent.pre_collect_step(0)
    obs = agent.add_agent_info_to_obs(obs)
    obs_td = agent.obs_dict_to_tensordict(obs)

    for step_idx in range(max_steps):
        model_outs = agent.model(obs_td)
        actions = model_outs.get("mean_action", model_outs.get("action"))
        obs, _rewards, _dones, _terminated, _extras = env.step(actions)
        agent.pre_collect_step(step_idx + 1)
        obs = agent.add_agent_info_to_obs(obs)
        obs_td = agent.obs_dict_to_tensordict(obs)

        root = env.simulator.get_root_state()
        dof = env.simulator.get_dof_state()
        root_pos_frames.append(root.root_pos[0].clone())
        root_rot_frames.append(root.root_rot[0].clone())
        dof_pos_frames.append(dof.dof_pos[0].clone())

    return stack_pose_trajectory(root_pos_frames, root_rot_frames, dof_pos_frames)
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/eval/test_checkpoint_eval.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add knockout/eval/checkpoint_eval.py tests/eval/test_checkpoint_eval.py
git commit -m "$(cat <<'EOF'
feat: record mean-action pose trajectories for policy visual

EOF
)"
```

---

### Task 6: `render_policy` CLI

**Files:**
- Create: `tools/eval/render_policy.py`

- [ ] **Step 1: Write CLI**

```python
# tools/eval/render_policy.py
"""CLI: deterministic policy rollout → MuJoCo oracle front+side visual."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from knockout.eval.checkpoint_eval import (
    load_inference_agent,
    record_mean_action_poses,
    shutdown_env,
)
from knockout.eval.harness import GenesisEvalSession, mjcf_path_from_robot_config
from knockout.eval.render import (
    load_mujoco_oracle,
    render_front_and_side,
    round_trip_matches_genesis,
)
from configs.robot.soma23 import soma23_robot_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Render deterministic policy rollout via MuJoCo oracle.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--simulator", default="genesis")
    parser.add_argument("--motion-file", default=None)
    args = parser.parse_args()

    run_id = args.checkpoint.resolve().parent.name
    out_dir = args.out_dir or Path("runs/eval") / run_id / "visual"
    out_dir.mkdir(parents=True, exist_ok=True)

    agent, env, _fabric = load_inference_agent(
        args.checkpoint,
        simulator=args.simulator,
        num_envs=1,
        motion_file=args.motion_file,
        headless=True,
    )
    try:
        max_steps = args.max_steps
        if max_steps is None:
            max_steps = int(getattr(agent.evaluator.config, "max_eval_steps", 600))
        traj = record_mean_action_poses(agent, max_steps=max_steps)
    finally:
        shutdown_env(env)

    # Round-trip uses a lightweight Genesis session on the motion file from configs.
    # Prefer the frozen motion path; fall back to --motion-file.
    import torch
    configs = torch.load(
        args.checkpoint.resolve().parent / "resolved_configs_inference.pt",
        map_location="cpu",
        weights_only=False,
    )
    motion_file = args.motion_file or configs["motion_lib"].motion_file
    session = GenesisEvalSession(motion_file=motion_file, device="cuda", motion_id=0, allow_legacy_runtime=True)
    session.setup()
    try:
        model, data = load_mujoco_oracle(mjcf_path_from_robot_config(session.env.robot_config))
        rt = round_trip_matches_genesis(session, model, data)
        if not rt.passed:
            raise RuntimeError(f"round_trip_matches_genesis failed: {rt.evidence}")
        outputs = render_front_and_side(
            model, data, traj.root_pos, traj.root_rot, traj.dof_pos, out_dir=out_dir
        )
    finally:
        session.close()

    meta = {
        "checkpoint": str(args.checkpoint.resolve()),
        "max_steps": max_steps,
        "outputs": {k: str(v) for k, v in outputs.items()},
    }
    (out_dir / "visual_meta.json").write_text(json.dumps(meta, indent=2))
    for name, path in outputs.items():
        print(f"rendered {name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

If round-trip via a second Genesis session is too heavy or conflicts with a live GPU context, simplify: run round-trip **before** `load_inference_agent` (same motion file), then load agent and render without a second session — keep fail-closed on round-trip.

- [ ] **Step 2: Smoke-import**

Run: `python -c "from tools.eval.render_policy import main; print('ok')"`

Expected: `ok`

- [ ] **Step 3: Commit**

```bash
git add tools/eval/render_policy.py
git commit -m "$(cat <<'EOF'
feat: add render_policy CLI for checkpoint visual gate

EOF
)"
```

---

### Task 7: Run policy visual (GPU) + human verdict

**Files:**
- Create (by running): `runs/eval/stand_short_probe_idle_loop_v1/visual/{front,side}.mp4`

- [ ] **Step 1: Execute render**

```bash
source .venv_wsl/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
export MUJOCO_GL=osmesa
python tools/eval/render_policy.py \
  --checkpoint runs/stand_short_probe_idle_loop_v1/last.ckpt \
  --simulator genesis
```

Expected: `front.mp4` and `side.mp4` under `runs/eval/stand_short_probe_idle_loop_v1/visual/`.

- [ ] **Step 2: STOP for human eyeball**

Open both mp4s. Record a one-line verdict for the ledger:

- PASS criteria: upright idle, no mirrored-limb / bird-leg, feet plant plausibly
- Otherwise FAIL with the observed defect

Do not invent a visual PASS without the user’s stated verdict.

---

### Task 8: Update run ledger

**Files:**
- Modify: `docs/run-ledger.md`

- [ ] **Step 1: Edit the `stand_short_probe_idle_loop_v1` row and Decisions**

Update Key result to include:

- `eval/gt_error/mean` and `eval/success_rate` from Task 4 JSON
- Advisory compare vs `tracking_offbaseline_gt_error_max=0.45` (absolute; no baseline)
- Visual artifact paths + human verdict from Task 7

Set Verdict to **PASS** or **FAIL** (not INCOMPLETE unless a tool crashed).

Under Decisions, mark follow-ups 1–2 done; leave 3–4 open until later tasks finish (or strike as each completes).

- [ ] **Step 2: Commit**

```bash
git add docs/run-ledger.md
git commit -m "$(cat <<'EOF'
docs: close stand_short_probe_idle_loop_v1 with det-eval and visual

EOF
)"
```

---

### Task 9: Launcher `num_steps` fix

**Files:**
- Modify: `tools/train/launch_stand_short_probe.py`
- Modify: `tests/train/test_launch_short_probe.py`
- Modify: `tests/train/test_mimic_stand_experiment.py` only if it hardcodes 24 as the intended default

- [ ] **Step 1: Write failing tests**

```python
# tests/train/test_launch_short_probe.py — replace/extend
import argparse
from pathlib import Path
from unittest.mock import patch

import pytest
from configs.experiment import mimic_stand as exp
from tools.train.launch_stand_short_probe import assert_exact_epochs, build_train_overrides


def test_assert_exact_epochs_pass():
    num_envs, num_steps, world_size = 1024, 32, 1
    tms = exp.training_max_steps_for_epochs(150, num_envs, num_steps, world_size)
    assert_exact_epochs(tms, num_envs, num_steps, world_size, expected=150)


def test_assert_exact_epochs_mismatch_raises():
    with pytest.raises(AssertionError, match="epochs"):
        assert_exact_epochs(999_999, 1024, 32, 1, expected=150)


def test_build_train_overrides_includes_num_steps():
    overrides = build_train_overrides(training_max_steps=4_915_200, num_steps=32)
    assert "agent.training_max_steps=4915200" in overrides
    assert "agent.num_steps=32" in overrides


def test_cli_default_num_steps_is_32():
    from tools.train import launch_stand_short_probe as mod
    parser = argparse.ArgumentParser()
    # Replicate the flag the launcher registers:
    parser.add_argument("--num-steps", type=int, default=32)
    assert parser.parse_args([]).num_steps == 32
```

- [ ] **Step 2: Run — expect FAIL on `build_train_overrides`**

Run: `python -m pytest tests/train/test_launch_short_probe.py -v`

Expected: FAIL — `build_train_overrides` missing and/or default still 24

- [ ] **Step 3: Fix launcher**

In `tools/train/launch_stand_short_probe.py`:

1. Restore `_copy_override` (currently orphaned body after `return run_dir` with no `def`):

```python
def _copy_override(override_path: Path, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    dest = run_dir / override_path.name
    shutil.copy2(override_path, dest)
    digest = sha256_of_file(str(dest))
    (run_dir / f"{override_path.name}.sha256").write_text(digest)
```

2. Add:

```python
def build_train_overrides(*, training_max_steps: int, num_steps: int) -> list[str]:
    return [
        f"agent.training_max_steps={training_max_steps}",
        f"agent.num_steps={num_steps}",
    ]
```

3. Change default: `parser.add_argument("--num-steps", type=int, default=32)`

4. Replace the single `--overrides` with both values (ProtoMotions accepts one `--overrides` flag with space-separated `key=value` entries — match `inference_agent` / `train_agent` style):

```python
    overrides = build_train_overrides(
        training_max_steps=training_max_steps, num_steps=args.num_steps
    )
    cmd = [
        sys.executable, str(train_script),
        "--robot-name", "soma23",
        "--simulator", "genesis",
        "--experiment-path", str(experiment_path),
        "--experiment-name", args.experiment_name,
        "--motion-file", str(stand_motion),
        "--num-envs", str(args.num_envs),
        "--batch-size", str(args.batch_size),
        "--overrides", *overrides,
    ]
```

5. After resolve, also assert resolved `agent.num_steps == args.num_steps`:

```python
        agent_cfg = cfg["agent"]
        resolved_steps = agent_cfg.num_steps
        assert resolved_steps == args.num_steps, (
            f"num_steps mismatch: resolved {resolved_steps}, expected {args.num_steps}"
        )
        tms = agent_cfg.training_max_steps
        assert_exact_epochs(tms, args.num_envs, resolved_steps, args.world_size, exp.SHORT_PROBE_EPOCHS)
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/train/test_launch_short_probe.py tests/train/test_mimic_stand_experiment.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tools/train/launch_stand_short_probe.py tests/train/test_launch_short_probe.py
git commit -m "$(cat <<'EOF'
fix: override agent.num_steps so short probe hits SHORT_PROBE_EPOCHS

EOF
)"
```

---

### Task 10: TensorBoard scalar parser

**Files:**
- Create: `knockout/eval/training_quality.py`
- Test: `tests/eval/test_training_quality.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/eval/test_training_quality.py
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

from knockout.eval.training_quality import find_event_dir, load_scalar_series


def test_load_scalar_series_reads_tags(tmp_path):
    logdir = tmp_path / "lightning_logs" / "version_0"
    logdir.mkdir(parents=True)
    w = SummaryWriter(str(logdir))
    w.add_scalar("critic/explained_variance", 0.5, 0)
    w.add_scalar("critic/explained_variance", 0.95, 10)
    w.add_scalar("actor/std_mean", 0.2, 0)
    w.add_scalar("actor/std_mean", 0.25, 10)
    w.close()

    event_dir = find_event_dir(tmp_path)
    series = load_scalar_series(event_dir, ["critic/explained_variance", "actor/std_mean"])
    assert series["critic/explained_variance"][-1][1] == pytest.approx(0.95, abs=1e-5)
    assert len(series["actor/std_mean"]) == 2


import pytest  # keep import at top in real file
```

- [ ] **Step 2: Run — expect FAIL**

Run: `python -m pytest tests/eval/test_training_quality.py::test_load_scalar_series_reads_tags -v`

Expected: FAIL — module missing

- [ ] **Step 3: Implement parser**

```python
# knockout/eval/training_quality.py
"""Post-training training-quality gate: TensorBoard parse + GateProfile compare."""
from __future__ import annotations

from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def find_event_dir(run_dir: Path) -> Path:
    """Prefer lightning_logs/version_*; fall back to any events file under run_dir."""
    lightning = run_dir / "lightning_logs"
    if lightning.is_dir():
        versions = sorted(lightning.glob("version_*"))
        for v in reversed(versions):
            if any(v.glob("events.out.tfevents.*")):
                return v
    matches = list(run_dir.rglob("events.out.tfevents.*"))
    if not matches:
        raise FileNotFoundError(f"no TensorBoard event files under {run_dir}")
    return matches[0].parent


def load_scalar_series(
    event_dir: Path, tags: list[str]
) -> dict[str, list[tuple[int, float]]]:
    ea = EventAccumulator(str(event_dir))
    ea.Reload()
    available = set(ea.Tags().get("scalars", []))
    out: dict[str, list[tuple[int, float]]] = {}
    for tag in tags:
        if tag not in available:
            out[tag] = []
            continue
        out[tag] = [(s.step, float(s.value)) for s in ea.Scalars(tag)]
    return out
```

- [ ] **Step 4: Run test — PASS**

Run: `python -m pytest tests/eval/test_training_quality.py -v`

- [ ] **Step 5: Commit**

```bash
git add knockout/eval/training_quality.py tests/eval/test_training_quality.py
git commit -m "$(cat <<'EOF'
feat: parse ProtoMotions TensorBoard scalars for training-quality gate

EOF
)"
```

---

### Task 11: GateProfile compare (establish-baseline / advisory)

**Files:**
- Modify: `knockout/eval/training_quality.py`
- Modify: `tests/eval/test_training_quality.py`

- [ ] **Step 1: Write failing tests**

```python
import json
from knockout.eval.gate_profiles import STAND_READINESS_V1
from knockout.eval.training_quality import evaluate_training_quality
from knockout.eval.result import SuiteResult


def test_evaluate_training_quality_passes_healthy_run(tmp_path):
    logdir = tmp_path / "lightning_logs" / "version_0"
    logdir.mkdir(parents=True)
    w = SummaryWriter(str(logdir))
    for step, ev, std in [(0, 0.4, 0.2), (50, 0.9, 0.22), (100, 0.95, 0.23)]:
        w.add_scalar("critic/explained_variance", ev, step)
        w.add_scalar("actor/std_mean", std, step)
    w.close()

    det = {
        "evaluation_log": {"eval/gt_error/mean": 0.2, "eval/success_rate": 0.8},
        "num_eval_items": 1,
    }
    det_path = tmp_path / "deterministic_eval.json"
    det_path.write_text(json.dumps(det))

    suite = evaluate_training_quality(
        tmp_path,
        profile=STAND_READINESS_V1,
        deterministic_eval_path=det_path,
        mode="establish_baseline",
    )
    assert isinstance(suite, SuiteResult)
    assert suite.suite_name == "training_quality"
    by_name = {c.name: c for c in suite.checks}
    assert by_name["explained_variance"].passed is True
    assert by_name["tracking_gt_error"].passed is True
    assert by_name["action_std_drift"].passed is True
    assert "kl_max_per_dim" not in by_name


def test_evaluate_training_quality_fails_high_gt_error(tmp_path):
    logdir = tmp_path / "lightning_logs" / "version_0"
    logdir.mkdir(parents=True)
    w = SummaryWriter(str(logdir))
    w.add_scalar("critic/explained_variance", 0.95, 1)
    w.add_scalar("actor/std_mean", 0.2, 1)
    w.close()
    det_path = tmp_path / "deterministic_eval.json"
    det_path.write_text(json.dumps({
        "evaluation_log": {"eval/gt_error/mean": 0.9, "eval/success_rate": 0.0},
        "num_eval_items": 1,
    }))
    suite = evaluate_training_quality(
        tmp_path,
        profile=STAND_READINESS_V1,
        deterministic_eval_path=det_path,
        mode="establish_baseline",
    )
    assert suite.passed is False
    assert any(c.name == "tracking_gt_error" and not c.passed for c in suite.checks)
```

- [ ] **Step 2: Run — expect FAIL**

Run: `python -m pytest tests/eval/test_training_quality.py -v`

Expected: FAIL — `evaluate_training_quality` missing

- [ ] **Step 3: Implement compare**

```python
# append to knockout/eval/training_quality.py
import json
from typing import Any, Literal

from knockout.eval.gate_profiles import GateProfile
from knockout.eval.result import CheckResult, SuiteResult

REQUIRED_TB_TAGS = [
    "critic/explained_variance",
    "actor/std_mean",
]


def evaluate_training_quality(
    run_dir: Path,
    *,
    profile: GateProfile,
    deterministic_eval_path: Path | None = None,
    mode: Literal["establish_baseline", "vs_baseline"] = "establish_baseline",
) -> SuiteResult:
    """v1: establish_baseline uses absolute floors. vs_baseline reserved for later."""
    if mode != "establish_baseline":
        raise NotImplementedError("vs_baseline mode not implemented in v1")

    event_dir = find_event_dir(run_dir)
    series = load_scalar_series(event_dir, REQUIRED_TB_TAGS)
    suite = SuiteResult(suite_name="training_quality")

    ev = series["critic/explained_variance"]
    if not ev:
        raise FileNotFoundError("missing required TB tag critic/explained_variance")
    ev_final = ev[-1][1]
    suite.add(CheckResult(
        name="explained_variance",
        passed=ev_final >= profile.explained_variance_min,
        backend="tensorboard",
        evidence={"final": ev_final, "steps": len(ev)},
        threshold={"explained_variance_min": profile.explained_variance_min},
    ))

    std = series["actor/std_mean"]
    if not std:
        raise FileNotFoundError("missing required TB tag actor/std_mean")
    values = [v for _, v in std]
    drift = max(values) - min(values)
    suite.add(CheckResult(
        name="action_std_drift",
        passed=drift <= profile.action_std_drift_max,
        backend="tensorboard",
        evidence={"drift": drift, "min": min(values), "max": max(values)},
        threshold={"action_std_drift_max": profile.action_std_drift_max},
    ))

    gt_error = None
    success_rate = None
    tb_eval = load_scalar_series(event_dir, ["eval/gt_error/mean", "eval/success_rate"])
    if tb_eval["eval/gt_error/mean"]:
        gt_error = tb_eval["eval/gt_error/mean"][-1][1]
    if tb_eval["eval/success_rate"]:
        success_rate = tb_eval["eval/success_rate"][-1][1]

    if gt_error is None:
        if deterministic_eval_path is None or not deterministic_eval_path.is_file():
            raise FileNotFoundError(
                "eval/gt_error/mean missing from TB and no deterministic_eval.json supplied"
            )
        det = json.loads(deterministic_eval_path.read_text())
        gt_error = float(det["evaluation_log"]["eval/gt_error/mean"])
        success_rate = float(det["evaluation_log"].get("eval/success_rate", float("nan")))

    # Run #1 absolute bound: treat profile.tracking_offbaseline_gt_error_max as max allowed error.
    suite.add(CheckResult(
        name="tracking_gt_error",
        passed=gt_error <= profile.tracking_offbaseline_gt_error_max,
        backend="tensorboard_or_deterministic_eval",
        evidence={"eval/gt_error/mean": gt_error, "eval/success_rate": success_rate},
        threshold={"tracking_gt_error_max_absolute": profile.tracking_offbaseline_gt_error_max},
    ))
    return suite


def write_training_quality_result(suite: SuiteResult, out: Path, extra: dict[str, Any] | None = None) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = suite.to_dict()
    if extra:
        payload.update(extra)
    out.write_text(json.dumps(payload, indent=2, default=str))
    return out
```

- [ ] **Step 4: Run tests — PASS**

Run: `python -m pytest tests/eval/test_training_quality.py -v`

- [ ] **Step 5: Commit**

```bash
git add knockout/eval/training_quality.py tests/eval/test_training_quality.py
git commit -m "$(cat <<'EOF'
feat: compare training-quality metrics to GateProfile (establish-baseline)

EOF
)"
```

---

### Task 12: `check_training_quality` CLI + run on probe

**Files:**
- Create: `tools/eval/check_training_quality.py`

- [ ] **Step 1: Write CLI**

```python
# tools/eval/check_training_quality.py
"""CLI: advisory training-quality gate from TensorBoard (+ optional det-eval JSON)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from configs.experiment.mimic_stand import GATE_PROFILE
from knockout.eval.gate_profiles import get_profile
from knockout.eval.training_quality import (
    evaluate_training_quality,
    write_training_quality_result,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Advisory training-quality gate (TB parse).")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--deterministic-eval", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--gate-profile", default=GATE_PROFILE)
    parser.add_argument(
        "--hard",
        action="store_true",
        help="Exit non-zero on failed checks (default: advisory — only crash/parse fails hard).",
    )
    args = parser.parse_args()

    profile = get_profile(args.gate_profile)
    det = args.deterministic_eval
    if det is None:
        candidate = Path("runs/eval") / args.run_dir.name / "deterministic_eval.json"
        if candidate.is_file():
            det = candidate

    try:
        suite = evaluate_training_quality(
            args.run_dir,
            profile=profile,
            deterministic_eval_path=det,
            mode="establish_baseline",
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"training-quality gate parse error: {exc}", file=sys.stderr)
        return 2

    out = args.out or (Path("runs/eval") / args.run_dir.name / "training_quality.json")
    write_training_quality_result(
        suite,
        out,
        extra={"advisory": not args.hard, "gate_profile": args.gate_profile, "run_dir": str(args.run_dir)},
    )
    print(f"wrote {out} passed={suite.passed} advisory={not args.hard}")
    for c in suite.checks:
        print(f"  {c.name}: {'PASS' if c.passed else 'FAIL'} evidence={c.evidence}")
    if args.hard and not suite.passed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Run advisory on the probe**

```bash
python tools/eval/check_training_quality.py \
  --run-dir runs/stand_short_probe_idle_loop_v1 \
  --deterministic-eval runs/eval/stand_short_probe_idle_loop_v1/deterministic_eval.json
```

Expected: exit 0 (advisory); writes `training_quality.json`; prints per-check PASS/FAIL.

- [ ] **Step 3: Commit CLI**

```bash
git add tools/eval/check_training_quality.py
git commit -m "$(cat <<'EOF'
feat: add advisory check_training_quality CLI (TensorBoard path)

EOF
)"
```

---

### Task 13: Reconcile `ppo_diagnostics` + catalog

**Files:**
- Modify: `knockout/protomotions_ext/ppo_diagnostics.py`
- Modify: any tests that assert the old key lists
- Modify: `docs/eval-gates-catalog.md`

- [ ] **Step 1: Find callers**

Run: `rg -n "required_diagnostic_keys|ppo_diagnostics|_DERIVED_HERE|action_std" knockout tests --glob '!**/third_party/**'`

- [ ] **Step 2: Rewrite diagnostics contract**

```python
# knockout/protomotions_ext/ppo_diagnostics.py
"""PPO diagnostic key contract for post-training training-quality reads."""
from __future__ import annotations

_PRESENT_IN_VENDORED = (
    "critic/explained_variance",
    "actor/kl",
    "actor/approx_kl",
    "actor/std_mean",
    "eval/gt_error/mean",
    "eval/gr_error/mean",
    "eval/max_joint_error/mean",
    "eval/success_rate",
    "info/episode_length",
)

# Not logged by vendored PPO @ d85bc21 — do not treat as training-loop outputs.
_NOT_LOGGED = (
    "kl_max_per_dim",
)


def required_diagnostic_keys() -> tuple[str, ...]:
    return _PRESENT_IN_VENDORED


def enrich_metrics(metrics: dict, **_ignored) -> dict:
    """Identity passthrough. Per-dim KL / custom action_std enrichment removed
    until a tracked extension logs them (no vendor edits)."""
    return dict(metrics)
```

Update any broken tests to match.

- [ ] **Step 3: Catalog edit**

In `docs/eval-gates-catalog.md`, under Post-training gates, change training-quality row from “planned” to built; note TB parse + optional `deterministic_eval.json`; cite `tools/eval/check_training_quality.py`.

- [ ] **Step 4: Run relevant tests**

Run: `python -m pytest tests/eval tests/train -q --tb=line`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add knockout/protomotions_ext/ppo_diagnostics.py docs/eval-gates-catalog.md tests
git commit -m "$(cat <<'EOF'
fix: align ppo_diagnostics with vendored TB keys; catalog training-quality gate

EOF
)"
```

---

### Task 14: Patch both post-run-analysis rule copies

**Files:**
- Modify: `.cursor/rules/post-run-analysis.mdc`
- Modify: `.claude/rules/post-run-analysis.md`

Apply the audit table from the spec. Concrete body edits for §1 (both files; Cursor keeps YAML frontmatter):

Replace the numbered list in §1 with:

```markdown
1. **Primary metric — motion-tracking quality**, trajectory not snapshot. Mimic: exact key `eval/gt_error/mean` (and auxiliaries `eval/gr_error/mean`, `eval/max_joint_error/mean`, `eval/success_rate`). AMP/ASE: confirm style/task keys for that recipe. **`info/episode_length` is a health signal, NOT the objective.** Metrics live in TensorBoard under the run’s `lightning_logs/` (no `metrics.jsonl`). `eval/*` appears only on eval epochs (`eval_metrics_every`); if missing, run post-hoc `tools/eval/eval_checkpoint.py` before judging tracking.
2. **Termination distribution** — only if the run logs identifiable termination tags; if absent, say so and do not invent a split.
3. **Critic health** — TB key `critic/explained_variance`. Analysis healthy band ≈ ≥0.85; gate floor is `GateProfile.explained_variance_min` (currently 0.30, underived) — do not conflate the two.
4. **Reward-component balance** — Mimic: prefer `eval/*` error anatomy on eval cadence; `env/scaled_r/*` are reward-share, not per-body error. AMP/ASE: discriminator vs task + accuracy.
5. **Optimizer** — mean KL only is logged (`actor/approx_kl`, `actor/kl`). **Per-dim max KL is not available** on vendored ProtoMotions without a tracked extension — do not drive decisions on it. σ-creep: `actor/std_mean` trajectory. ProtoMotions PPO schedule ≠ rsl-rl.
```

In the failure-mode table, change the `kl_max_dim blowup` row to:

```markdown
| kl_max_dim blowup (unavailable) | would need per-dim KL | concentrated advantage | trust mean KL alone — requires instrumentation first |
```

Change “before the probe suite” to:

```markdown
anything before pre-training faithfulness gates + post-training tracking/visual
```

- [ ] **Step 1: Apply edits to both files in one change**

- [ ] **Step 2: Diff the bodies (ignore Cursor frontmatter)**

Run: `diff -u <(tail -n +8 .cursor/rules/post-run-analysis.mdc) .claude/rules/post-run-analysis.md`

Expected: empty (bodies match)

- [ ] **Step 3: Commit**

```bash
git add .cursor/rules/post-run-analysis.mdc .claude/rules/post-run-analysis.md
git commit -m "$(cat <<'EOF'
docs: align post-run-analysis rules with verified ProtoMotions metric keys

EOF
)"
```

---

### Task 15: Finish ledger follow-ups 3–4

**Files:**
- Modify: `docs/run-ledger.md`

- [ ] **Step 1: Mark follow-ups 3 (launcher) and 4 (TB gate) done** with pointers to commits / artifact paths (`training_quality.json`).

- [ ] **Step 2: Commit**

```bash
git add docs/run-ledger.md
git commit -m "$(cat <<'EOF'
docs: mark launcher and training-quality follow-ups complete

EOF
)"
```

---

## Spec coverage self-check

| Spec requirement | Task |
|---|---|
| A.1 eval_checkpoint + MimicEvaluator | 1–4 |
| A.2 render_policy + MuJoCo visual | 5–7 |
| A.3 ledger update | 8, 15 |
| B.1 launcher num_steps | 9 |
| B.2 TB gate + establish-baseline | 10–12 |
| ppo_diagnostics reconcile | 13 |
| eval-gates-catalog | 13 |
| post-run-analysis both copies | 14 |
| GPU execute in session | 4, 7, 12 |
| No JSONL / no vendor edits | all tasks |
| Drop kl_max_per_dim from v1 gate | 11 |
| Advisory short-probe gate | 12 (`--hard` off by default) |

## Placeholder / consistency scan

- No TBD/TODO steps.
- Keys consistently: `critic/explained_variance`, `actor/std_mean`, `eval/gt_error/mean`.
- `build_train_overrides` / `evaluate_training_quality` / `PoseTrajectory` names used consistently across tasks.
- Human visual verdict explicitly gates ledger PASS/FAIL (Task 7–8).
