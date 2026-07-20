# Stand init-orientation RSI — Implementation Plan

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add root-orientation Reference-State-Init noise (`reset_noise.root_rot_noise=[0.1,0.1,0.2]` rad) as a single-variable retrain of `stand_short_probe_idle_hands_on_back_v1`, to test whether the roll-asymmetric recovery-margin basin is training-init-distribution-limited.

**Architecture:** A **new** experiment module `configs/experiment/mimic_stand_rsi.py` wraps the vendored plain-Mimic `configure_robot_and_simulator` and sets `robot_config.reset_noise` (orientation only). The baseline `mimic_stand.py` stays verbatim (its identity test unchanged). The launcher is generalized with a `--experiment-module` arg (default = baseline) so it can point the training subprocess at the RSI module; `reset_noise` resolves into `resolved_configs.pt` at config time (no `--override`, so a from-scratch run bakes it in). Then run the standard pre/post-training gate ladder and record a ledger row.

**Tech Stack:** ProtoMotions (vendored pin `d85bc21`, no edits under `third_party/`), Genesis (`genesis-world==1.0.0`), Python, pytest. Env: WSL2, `source .venv_wsl/bin/activate`, `export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH`.

**Spec:** `docs/superpowers/specs/2026-07-13-stand-init-orientation-rsi-design.md`

---

## File Structure

- **Create** `configs/experiment/mimic_stand_rsi.py` — RSI variant experiment. Re-exports everything from `mimic_stand` verbatim except a local `configure_robot_and_simulator` that calls the vendored one, then sets `reset_noise.root_rot_noise=[0.1,0.1,0.2]` (all other noise fields 0, no domain randomization).
- **Create** `tests/train/test_mimic_stand_rsi_experiment.py` — asserts the wrapper calls the vendored recipe (contact bodies set), sets orientation-only `reset_noise`, adds no domain randomization, and re-exports the epoch math identically.
- **Modify** `tools/train/launch_stand_short_probe.py` — replace hardcoded experiment path + `mimic_stand` import with a `--experiment-module` arg (default `configs.experiment.mimic_stand`); extract a testable `resolve_experiment()` helper.
- **Create** `tests/train/test_launch_experiment_module.py` — unit-tests `resolve_experiment()` for the baseline and RSI modules.
- **Leave unchanged** `configs/experiment/mimic_stand.py` and `tests/train/test_mimic_stand_experiment.py` (baseline stays verbatim; its `is vendored.configure_robot_and_simulator` assertion must still hold).

Environment note for **every** `pytest` / training step:

```bash
source .venv_wsl/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
```

---

## Task 1: RSI experiment module

**Files:**
- Create: `configs/experiment/mimic_stand_rsi.py`
- Test: `tests/train/test_mimic_stand_rsi_experiment.py`

- [ ] **Step 1: Write the failing test**

Create `tests/train/test_mimic_stand_rsi_experiment.py`:

```python
"""mimic_stand_rsi is a single-variable variant of the plain-Mimic stand recipe:
it wraps the vendored configure_robot_and_simulator and adds orientation-only
reset_noise (root_rot_noise=[0.1,0.1,0.2]), no domain randomization, and
re-exports the epoch math from mimic_stand unchanged."""
import argparse

from configs.experiment import mimic_stand as base
from configs.experiment import mimic_stand_rsi as rsi
from configs.robot.soma23 import soma23_robot_config


def _configure():
    robot_cfg = soma23_robot_config()
    # Neither the vendored plain recipe nor the RSI wrapper reads simulator_cfg.
    rsi.configure_robot_and_simulator(robot_cfg, None, argparse.Namespace())
    return robot_cfg


def test_reset_noise_is_orientation_at_reference_magnitude():
    robot_cfg = _configure()
    assert robot_cfg.reset_noise is not None
    assert list(robot_cfg.reset_noise.root_rot_noise) == [0.1, 0.1, 0.2]


def test_reset_noise_is_orientation_only():
    robot_cfg = _configure()
    n = robot_cfg.reset_noise
    assert n.dof_pos_noise == 0.0
    assert n.dof_vel_noise == 0.0
    assert n.root_pos_noise == 0.0
    assert n.root_vel_noise == 0.0
    assert n.root_ang_vel_noise == 0.0


def test_wrapper_still_applies_vendored_contact_bodies():
    robot_cfg = _configure()
    # Vendored configure adds foot contact bodies; wrapper must call it.
    assert robot_cfg.contact_bodies == [
        "all_left_foot_bodies",
        "all_right_foot_bodies",
    ]


def test_reexports_epoch_math_from_baseline():
    assert rsi.SHORT_PROBE_EPOCHS is base.SHORT_PROBE_EPOCHS
    assert rsi.GATE_PROFILE == base.GATE_PROFILE
    assert rsi.build_train_overrides is base.build_train_overrides
    assert rsi.training_max_steps_for_epochs is base.training_max_steps_for_epochs


def test_does_not_mutate_baseline_configure():
    # Baseline configure_robot_and_simulator must stay the vendored function.
    import examples.experiments.mimic.mlp as vendored

    assert base.configure_robot_and_simulator is vendored.configure_robot_and_simulator
    assert rsi.configure_robot_and_simulator is not vendored.configure_robot_and_simulator
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/train/test_mimic_stand_rsi_experiment.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'configs.experiment.mimic_stand_rsi'`.

- [ ] **Step 3: Write minimal implementation**

Create `configs/experiment/mimic_stand_rsi.py`:

```python
"""Init-orientation RSI variant of the plain-Mimic stand experiment.

Single-variable change vs mimic_stand: adds root-orientation reset noise
(reset_noise.root_rot_noise=[roll, pitch, yaw] rad). Everything else — reward
recipe, epoch math, gate profile, env/agent config — is the baseline verbatim.
No domain randomization (see spec: orientation-only to keep the single-variable
read of the recovery-margin basin).
"""
from __future__ import annotations

import argparse

from examples.experiments.mimic.mlp import (
    configure_robot_and_simulator as _vendored_configure,
)
from protomotions.robot_configs.base import RobotConfig
from protomotions.simulator.base_simulator.config import (
    RobotNoiseConfig,
    SimulatorConfig,
)

from configs.experiment.mimic_stand import (  # noqa: F401  (re-exported for train_agent + launcher)
    EVAL_METRICS_EVERY,
    GATE_PROFILE,
    SHORT_PROBE_EPOCHS,
    agent_config,
    apply_inference_overrides,
    build_train_overrides,
    env_config,
    motion_lib_config,
    scene_lib_config,
    terrain_config,
    training_max_steps_for_epochs,
)

# [roll, pitch, yaw] radians. Matches the BeyondMimic reference root_rot_noise
# (mlp_bm_l2c2.py). Orientation-only by design — see spec deviation note.
STAND_INIT_ROOT_ROT_NOISE = [0.1, 0.1, 0.2]


def configure_robot_and_simulator(
    robot_cfg: RobotConfig, simulator_cfg: SimulatorConfig, args: argparse.Namespace
) -> None:
    """Vendored plain-Mimic robot/sim config, plus orientation-only RSI."""
    _vendored_configure(robot_cfg, simulator_cfg, args)
    robot_cfg.reset_noise = RobotNoiseConfig(
        root_rot_noise=list(STAND_INIT_ROOT_ROT_NOISE)
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/train/test_mimic_stand_rsi_experiment.py -v`
Expected: PASS (5 tests).

If `test_reset_noise_is_orientation_only` fails on a field name, open `third_party/ProtoMotions/protomotions/simulator/base_simulator/config.py` (class `RobotNoiseConfig`, ~line 312) and match the exact default field names — do not change the assertion intent (all non-`root_rot_noise` fields must be falsy/zero).

- [ ] **Step 5: Confirm the baseline identity test still passes**

Run: `python -m pytest tests/train/test_mimic_stand_experiment.py -v`
Expected: PASS (baseline `configure_robot_and_simulator is vendored...` unchanged).

- [ ] **Step 6: Commit**

```bash
git add configs/experiment/mimic_stand_rsi.py tests/train/test_mimic_stand_rsi_experiment.py
git commit -m "$(cat <<'EOF'
feat: add mimic_stand_rsi experiment with orientation-only reset noise

Single-variable variant of the plain-Mimic stand recipe that adds
reset_noise.root_rot_noise=[0.1,0.1,0.2] rad to broaden the training init
distribution. Baseline mimic_stand stays verbatim.
EOF
)"
```

---

## Task 2: Launcher `--experiment-module` generalization

**Files:**
- Modify: `tools/train/launch_stand_short_probe.py`
- Test: `tests/train/test_launch_experiment_module.py`

- [ ] **Step 1: Write the failing test**

Create `tests/train/test_launch_experiment_module.py`:

```python
"""The launcher resolves an experiment module by dotted path so training runs
can select the baseline or a variant (e.g. mimic_stand_rsi) without editing the
launcher. resolve_experiment returns (module, file_path)."""
from pathlib import Path

from tools.train.launch_stand_short_probe import resolve_experiment


def test_resolves_baseline_module_by_default_dotted_path():
    module, path = resolve_experiment("configs.experiment.mimic_stand")
    assert module.SHORT_PROBE_EPOCHS == 500
    assert path.name == "mimic_stand.py"
    assert path.is_file()


def test_resolves_rsi_variant_module():
    module, path = resolve_experiment("configs.experiment.mimic_stand_rsi")
    assert path.name == "mimic_stand_rsi.py"
    assert path.is_file()
    assert list(module.STAND_INIT_ROOT_ROT_NOISE) == [0.1, 0.1, 0.2]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/train/test_launch_experiment_module.py -v`
Expected: FAIL — `ImportError: cannot import name 'resolve_experiment'`.

- [ ] **Step 3: Write minimal implementation**

In `tools/train/launch_stand_short_probe.py`:

Replace the top-level import (currently line 13):

```python
from configs.experiment import mimic_stand as exp
```

with:

```python
import importlib
```

(Keep the other imports. `importlib` is added; the static `mimic_stand as exp` import is removed because `exp` is now resolved at runtime.)

Add this helper above `main()` (e.g. after `_copy_override`):

```python
def resolve_experiment(module_dotted: str):
    """Import an experiment module by dotted path; return (module, file_path)."""
    module = importlib.import_module(module_dotted)
    return module, Path(module.__file__).resolve()
```

In `main()`, add the CLI arg (next to the other `parser.add_argument` calls):

```python
    parser.add_argument(
        "--experiment-module",
        default="configs.experiment.mimic_stand",
        help="Dotted path to the experiment module (default: plain-Mimic stand).",
    )
```

Replace, in `main()`, the runtime use of `exp` and the hardcoded path. Where the code currently reads:

```python
    profile = get_profile(exp.GATE_PROFILE)
```

insert the resolution just before it:

```python
    exp, experiment_path = resolve_experiment(args.experiment_module)
    profile = get_profile(exp.GATE_PROFILE)
```

and delete the later hardcoded assignment (currently line 95):

```python
    experiment_path = REPO_ROOT / "configs" / "experiment" / "mimic_stand.py"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/train/test_launch_experiment_module.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Confirm the launcher still imports and its arg wiring is intact**

Run: `python tools/train/launch_stand_short_probe.py --help`
Expected: help text lists `--experiment-module` with default `configs.experiment.mimic_stand`; no import errors.

- [ ] **Step 6: Commit**

```bash
git add tools/train/launch_stand_short_probe.py tests/train/test_launch_experiment_module.py
git commit -m "$(cat <<'EOF'
feat: launcher --experiment-module to select stand experiment variant

Generalizes the hardcoded mimic_stand path so training can target the RSI
variant. Default preserves baseline behavior. Adds resolve_experiment helper.
EOF
)"
```

---

## Task 3: Full test sweep + pre-launch config-wired dry check

**Files:** none created; verification only.

- [ ] **Step 1: Run the train-config test suite**

Run: `python -m pytest tests/train -v`
Expected: PASS (baseline, RSI, launcher tests all green).

- [ ] **Step 2: Obs-faithfulness gate (rig/env unchanged — run if stale)**

Per `training-execution-protocols.mdc` §1: rig/env unchanged since `stand_short_probe_idle_hands_on_back_v1`. If the last obs-faithfulness result predates the current soma23 port, run it on Genesis; hard stop on any FAIL:

Run: `python -m pytest tests/eval -k obs_faithfulness -v` (or the suite entry `knockout/eval/suites/obs_faithfulness.py` if invoked directly)
Expected: PASS. If no stale concern, record "reused — rig/env unchanged" in the ledger.

- [ ] **Step 3: Commit any test-only fixups (if needed)**

If Steps 1–2 required a fixup, commit it; otherwise skip. Do not proceed to launch with a red suite.

---

## Task 4: Launch the RSI training run (operational — not TDD)

**Files:** none. Produces `runs/stand_short_probe_idle_hands_on_back_rsi_v1/`.

> Hard stop on any failure. This is a real Genesis training run; follow `training-execution-protocols.mdc`.

- [ ] **Step 1: Launch (500 epochs, from scratch)**

```bash
source .venv_wsl/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH

python tools/train/launch_stand_short_probe.py \
  --stand-motion runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt \
  --experiment-module configs.experiment.mimic_stand_rsi \
  --experiment-name stand_short_probe_idle_hands_on_back_rsi_v1 \
  --num-envs 1024 \
  --num-steps 32 \
  --batch-size 16384
```

Expected: run completes 500 epochs without NaN/crash; launcher's built-in epoch/`num_steps` assertion on `resolved_configs.pt` passes.

- [ ] **Step 2: Config-wired assert (post-launch, hard gate)**

Run:

```bash
python - <<'PY'
import torch
c = torch.load("runs/stand_short_probe_idle_hands_on_back_rsi_v1/resolved_configs.pt", weights_only=False)
robot = c.get("robot") or c.get("robot_config")
rn = robot.reset_noise
assert rn is not None, "reset_noise missing from resolved_configs"
assert list(rn.root_rot_noise) == [0.1, 0.1, 0.2], rn.root_rot_noise
assert rn.dof_pos_noise == 0.0 and rn.root_pos_noise == 0.0, "non-orientation noise leaked"
agent = c.get("agent") or c.get("agent_config")
assert agent.num_steps == 32
print("config-wired OK: reset_noise.root_rot_noise=", list(rn.root_rot_noise))
PY
```

Expected: prints `config-wired OK: reset_noise.root_rot_noise= [0.1, 0.1, 0.2]`. If the top-level key names differ, inspect `resolved_configs.pt` keys and adjust the accessor — the assertion intent (orientation-only reset noise present; `num_steps=32`) must hold.

---

## Task 5: Post-training gate ladder (operational — hard stops in order)

**Files:** produces `runs/eval/stand_short_probe_idle_hands_on_back_rsi_v1/`.

- [ ] **Step 1: Training-quality (advisory)**

Run: `python tools/eval/check_training_quality.py --run-dir runs/stand_short_probe_idle_hands_on_back_rsi_v1`
Read: `eval/gt_error/mean` slope and `critic/explained_variance`. **Watch min-criterion #4** — if clean tracking plateaus well above the no-RSI 0.072 m without a clean solve, that is the pre-declared "RSI too aggressive" signal (fallback = narrower `[0.05,0.05,0.1]`, a follow-up spec — do not widen).

- [ ] **Step 2: Deterministic eval (hard gate)**

Run: `python tools/eval/eval_checkpoint.py --checkpoint runs/stand_short_probe_idle_hands_on_back_rsi_v1/last.ckpt --out runs/eval/stand_short_probe_idle_hands_on_back_rsi_v1/deterministic_eval.json`
Pass: `eval/gt_error/mean` ≤ 0.45 m and `eval/success_rate` = 1.0. Hard stop if not.

- [ ] **Step 3: Policy visual (human gate)**

Run: `python tools/eval/render_policy.py --checkpoint runs/stand_short_probe_idle_hands_on_back_rsi_v1/last.ckpt --out runs/eval/stand_short_probe_idle_hands_on_back_rsi_v1/visual/`
Pass: human confirms upright idle, no plank topple; arms-on-back acceptable.

- [ ] **Step 4: Margin eval (report-only; the point of the run)**

Run: `python tools/eval/eval_margin.py --checkpoint runs/stand_short_probe_idle_hands_on_back_rsi_v1/last.ckpt --render-worst --out runs/eval/stand_short_probe_idle_hands_on_back_rsi_v1/margin/`
Read: `kick_frame: reference_body`; clean δ=0 reproduces det-eval `gt_error`. Compare the recovery basin against the `stand_short_probe_idle_hands_on_back_v1` table (roll ±5° both signs is the stretch target). Confirm eval spawned clean (`reset_noise` disabled at eval — no training noise leakage).

---

## Task 6: Record results in the run ledger

**Files:**
- Modify: `docs/run-ledger.md`

- [ ] **Step 1: Add the run row + Decisions block**

Add one `| Run | Change | Key result | Verdict |` row for `stand_short_probe_idle_hands_on_back_rsi_v1` and a Decisions block. Decisions **must** state (per spec):
- Single-variable = `reset_noise.root_rot_noise=[0.1,0.1,0.2]` only (orientation), no DR; from scratch; `resolved_configs.pt` config-wired assert passed.
- Clean-tracking comparison vs `stand_short_probe_idle_hands_on_back_v1` (det `gt_error`, success, visual) — did RSI preserve the deployable policy (min criterion #4)?
- **Margin basin side-by-side** vs the no-RSI table (roll/pitch ±5° both signs; worst condition) — this is the hypothesis verdict.
- **Hypothesis verdict:** init-distribution-limited (basin widened) vs not (basin unchanged → escalate to BeyondMimic recipe, not more RSI).
- Phase 2 stand exit remains **unclaimed** unless the stretch margin criterion is met.

Use the actual numbers from Tasks 4–5 artifacts. Keep facts grounded in the JSON/TB, not prose.

- [ ] **Step 2: Commit**

```bash
git add docs/run-ledger.md
git commit -m "$(cat <<'EOF'
docs: ledger row for stand_short_probe_idle_hands_on_back_rsi_v1

Records the orientation-RSI retrain result: clean-tracking preservation and the
recovery-margin basin side-by-side vs the no-RSI run, with the
init-distribution-limited hypothesis verdict.
EOF
)"
```

---

## Self-Review (completed by plan author)

- **Spec coverage:** mechanism/wiring (Task 1–2), single-variable `root_rot_noise`-only (Task 1 tests), held-out margin guarantee (Task 5 Step 4 note: eval disables `reset_noise`), config-wired assert (Task 4 Step 2), pre-training gates (Task 3), post-training ladder + success criteria (Task 5), forward check / narrower-RSI fallback (Task 5 Step 1), ledger row (Task 6). Deviation note (orientation-only vs full reference block) encoded in the module docstring and Task 1 tests.
- **Placeholder scan:** none — all steps carry concrete code/commands. The two `resolved_configs.pt` / `RobotNoiseConfig` field-name notes are explicit "verify against source" fallbacks with the assertion intent fixed, not TBDs.
- **Type consistency:** `configure_robot_and_simulator(robot_cfg, simulator_cfg, args)` signature matches vendored; `resolve_experiment(module_dotted) -> (module, Path)` used identically in launcher and its test; `STAND_INIT_ROOT_ROT_NOISE` referenced consistently in module + launcher test.

## Execution note (git)

This repo **is** git-tracked (`.git` present), so the commit steps apply. Follow the repo's convention (no `git config` changes, no force ops). Training runs (Tasks 4–6) are gated by `training-execution-protocols.mdc`; do not mark them DONE on green tests alone — judge against the spec's enumerated success criteria.
