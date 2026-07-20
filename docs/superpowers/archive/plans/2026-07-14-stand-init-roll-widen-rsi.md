# Stand init-orientation RSI — roll-widen retrain — Implementation Plan

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Single-variable retrain of `stand_short_probe_idle_hands_on_back_rsi_v1` that widens the roll component of `reset_noise.root_rot_noise` from 0.1 → 0.2 rad (`[0.2, 0.1, 0.2]`), to test whether the roll recovery-margin basin is bounded by the roll init support (target: roll ±10° both signs recover).

**Architecture:** A behavior-preserving refactor of `configs/experiment/mimic_stand_rsi.py` exposes a `make_configure_robot_and_simulator(root_rot_noise)` factory (rsi_v1 keeps `[0.1,0.1,0.2]` and all its tests). A thin new `configs/experiment/mimic_stand_rsi_wide.py` re-uses that factory at `[0.2,0.1,0.2]`. The launcher already accepts `--experiment-module`, so no launcher change — point the training subprocess at the wide module; `reset_noise` resolves into `resolved_configs.pt` at config time (from-scratch run, no `--override`). Then run the standard pre/post-training gate ladder and record a ledger row.

**Tech Stack:** ProtoMotions (vendored pin `d85bc21`, no edits under `third_party/`), Genesis (`genesis-world==1.0.0`), Python, pytest. Env: WSL2, `source .venv_wsl/bin/activate`, `export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH`.

**Spec:** `docs/superpowers/specs/2026-07-14-stand-init-roll-widen-rsi-design.md`

---

## File Structure

- **Modify** `configs/experiment/mimic_stand_rsi.py` — extract `make_configure_robot_and_simulator(root_rot_noise)`; keep `STAND_INIT_ROOT_ROT_NOISE=[0.1,0.1,0.2]` and `configure_robot_and_simulator = make_configure_robot_and_simulator(STAND_INIT_ROOT_ROT_NOISE)`. Behavior identical for rsi_v1.
- **Create** `configs/experiment/mimic_stand_rsi_wide.py` — re-export the `mimic_stand` composition; define `STAND_INIT_ROOT_ROT_NOISE_WIDE=[0.2,0.1,0.2]`; set `configure_robot_and_simulator` from the imported factory.
- **Create** `tests/train/test_mimic_stand_rsi_wide_experiment.py` — asserts the wide module wraps the vendored recipe (contact bodies set), sets `root_rot_noise==[0.2,0.1,0.2]` orientation-only, and re-exports the epoch math unchanged.
- **Modify** `tests/train/test_mimic_stand_rsi_experiment.py` — add one test that `make_configure_robot_and_simulator` exists and yields the reference magnitude (guards the refactor). Leave the existing assertions unchanged.
- **Leave unchanged** `configs/experiment/mimic_stand.py`, `tests/train/test_mimic_stand_experiment.py`, `tools/train/launch_stand_short_probe.py`.

Environment note for **every** `pytest` / training step:

```bash
source .venv_wsl/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
```

---

## Task 1: Behavior-preserving factory refactor of `mimic_stand_rsi.py`

**Files:**
- Modify: `configs/experiment/mimic_stand_rsi.py`
- Test: `tests/train/test_mimic_stand_rsi_experiment.py`

- [ ] **Step 1: Add a failing test for the factory**

Append to `tests/train/test_mimic_stand_rsi_experiment.py`:

```python
def test_factory_yields_reference_magnitude():
    import argparse as ap

    configure = rsi.make_configure_robot_and_simulator([0.1, 0.1, 0.2])
    robot_cfg = soma23_robot_config()
    configure(robot_cfg, None, ap.Namespace())
    assert list(robot_cfg.reset_noise.root_rot_noise) == [0.1, 0.1, 0.2]
    assert robot_cfg.reset_noise.dof_pos_noise == 0.0


def test_module_configure_is_built_from_factory_reference_value():
    assert list(rsi.STAND_INIT_ROOT_ROT_NOISE) == [0.1, 0.1, 0.2]
```

- [ ] **Step 2: Run the new test to verify it fails**

Run: `python -m pytest tests/train/test_mimic_stand_rsi_experiment.py::test_factory_yields_reference_magnitude -v`
Expected: FAIL with `AttributeError: module 'configs.experiment.mimic_stand_rsi' has no attribute 'make_configure_robot_and_simulator'`.

- [ ] **Step 3: Refactor the module to expose the factory**

Replace the tail of `configs/experiment/mimic_stand_rsi.py` (from the `STAND_INIT_ROOT_ROT_NOISE` constant through the `configure_robot_and_simulator` def) with:

```python
# [roll, pitch, yaw] radians. Matches the BeyondMimic reference root_rot_noise
# (mlp_bm_l2c2.py). Orientation-only by design — see spec deviation note.
STAND_INIT_ROOT_ROT_NOISE = [0.1, 0.1, 0.2]


def make_configure_robot_and_simulator(root_rot_noise):
    """Factory: vendored plain-Mimic robot/sim config, plus orientation-only RSI
    at the given root_rot_noise ([roll, pitch, yaw] rad)."""

    def _configure(
        robot_cfg: RobotConfig,
        simulator_cfg: SimulatorConfig,
        args: argparse.Namespace,
    ) -> None:
        _vendored_configure(robot_cfg, simulator_cfg, args)
        robot_cfg.reset_noise = RobotNoiseConfig(root_rot_noise=list(root_rot_noise))

    return _configure


configure_robot_and_simulator = make_configure_robot_and_simulator(
    STAND_INIT_ROOT_ROT_NOISE
)
```

- [ ] **Step 4: Run the full rsi test module to verify refactor is behavior-preserving**

Run: `python -m pytest tests/train/test_mimic_stand_rsi_experiment.py -v`
Expected: PASS — all pre-existing tests (`test_reset_noise_is_orientation_at_reference_magnitude`, `test_reset_noise_is_orientation_only`, `test_wrapper_still_applies_vendored_contact_bodies`, `test_reexports_epoch_math_from_baseline`, `test_does_not_mutate_baseline_configure`) plus the two new ones.

- [ ] **Step 5: Commit**

```bash
git add configs/experiment/mimic_stand_rsi.py tests/train/test_mimic_stand_rsi_experiment.py
git commit -m "refactor: expose make_configure_robot_and_simulator factory in mimic_stand_rsi"
```

---

## Task 2: New `mimic_stand_rsi_wide` experiment module

**Files:**
- Create: `configs/experiment/mimic_stand_rsi_wide.py`
- Test: `tests/train/test_mimic_stand_rsi_wide_experiment.py`

- [ ] **Step 1: Write the failing test**

Create `tests/train/test_mimic_stand_rsi_wide_experiment.py`:

```python
"""mimic_stand_rsi_wide is a single-variable variant of mimic_stand_rsi: it widens
the roll component of root_rot_noise to 0.2 rad ([0.2,0.1,0.2]) via the shared
factory, adds no domain randomization, and re-exports the epoch math from
mimic_stand unchanged."""
import argparse

from configs.experiment import mimic_stand as base
from configs.experiment import mimic_stand_rsi_wide as wide
from configs.robot.soma23 import soma23_robot_config


def _configure():
    robot_cfg = soma23_robot_config()
    wide.configure_robot_and_simulator(robot_cfg, None, argparse.Namespace())
    return robot_cfg


def test_reset_noise_widens_roll_to_0p2():
    robot_cfg = _configure()
    assert robot_cfg.reset_noise is not None
    assert list(robot_cfg.reset_noise.root_rot_noise) == [0.2, 0.1, 0.2]


def test_reset_noise_is_orientation_only():
    n = _configure().reset_noise
    assert n.dof_pos_noise == 0.0
    assert n.dof_vel_noise == 0.0
    assert n.root_pos_noise == 0.0
    assert n.root_vel_noise == 0.0
    assert n.root_ang_vel_noise == 0.0


def test_wrapper_still_applies_vendored_contact_bodies():
    import examples.experiments.mimic.mlp as vendored

    baseline = soma23_robot_config()
    vendored.configure_robot_and_simulator(baseline, None, argparse.Namespace())
    assert _configure().contact_bodies == baseline.contact_bodies
    assert _configure().contact_bodies


def test_reexports_epoch_math_from_baseline():
    assert wide.SHORT_PROBE_EPOCHS is base.SHORT_PROBE_EPOCHS
    assert wide.GATE_PROFILE == base.GATE_PROFILE
    assert wide.build_train_overrides is base.build_train_overrides
    assert wide.training_max_steps_for_epochs is base.training_max_steps_for_epochs
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/train/test_mimic_stand_rsi_wide_experiment.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'configs.experiment.mimic_stand_rsi_wide'`.

- [ ] **Step 3: Create the module**

Create `configs/experiment/mimic_stand_rsi_wide.py`:

```python
"""Roll-widen variant of the orientation-RSI stand experiment.

Single-variable change vs mimic_stand_rsi: the roll component of
reset_noise.root_rot_noise 0.1 -> 0.2 rad ([0.2, 0.1, 0.2]), to extend the roll
recovery-margin basin to +-10deg. Everything else -- recipe, epoch math, gate
profile, env/agent config -- is the baseline verbatim, via the shared factory.
No domain randomization.
"""
from __future__ import annotations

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
from configs.experiment.mimic_stand_rsi import make_configure_robot_and_simulator

# [roll, pitch, yaw] radians. Roll widened 0.1 -> 0.2 (±11.5°) to cover the ±10°
# margin kick; pitch/yaw unchanged from mimic_stand_rsi. See spec deviation note.
STAND_INIT_ROOT_ROT_NOISE_WIDE = [0.2, 0.1, 0.2]

configure_robot_and_simulator = make_configure_robot_and_simulator(
    STAND_INIT_ROOT_ROT_NOISE_WIDE
)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/train/test_mimic_stand_rsi_wide_experiment.py -v`
Expected: PASS (all four tests).

- [ ] **Step 5: Run the full train test suite to confirm no regression**

Run: `python -m pytest tests/train -v`
Expected: PASS — baseline, rsi, and rsi_wide experiment tests all green.

- [ ] **Step 6: Commit**

```bash
git add configs/experiment/mimic_stand_rsi_wide.py tests/train/test_mimic_stand_rsi_wide_experiment.py
git commit -m "feat: add mimic_stand_rsi_wide experiment (root_rot_noise roll 0.2)"
```

---

## Task 3: Pre-training gates (before launch)

Rig/env/clip unchanged from rsi_v1; only the roll `reset_noise` magnitude changes. Do not launch until every check below is green (`training-execution-protocols.mdc` §1).

- [ ] **Step 1: Confirm the reused clip is still admitted**

Run:

```bash
cat runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt.provenance.json 2>/dev/null || \
ls runs/stand_probe/idle_hands_on_back_v1/
```

Expected: provenance sidecar present with `admission_passed: true`; same file rsi_v1 used (digest `8fade2e5…`). No rebuild.

- [ ] **Step 2: Verify the wide module resolves and yields the right noise (dry, no training)**

Run:

```bash
python -c "
import argparse
from configs.experiment import mimic_stand_rsi_wide as w
from configs.robot.soma23 import soma23_robot_config
r = soma23_robot_config()
w.configure_robot_and_simulator(r, None, argparse.Namespace())
print('root_rot_noise', list(r.reset_noise.root_rot_noise))
assert list(r.reset_noise.root_rot_noise) == [0.2, 0.1, 0.2]
print('SHORT_PROBE_EPOCHS', w.SHORT_PROBE_EPOCHS)
print('OK')
"
```

Expected: prints `root_rot_noise [0.2, 0.1, 0.2]`, `SHORT_PROBE_EPOCHS 500`, `OK`.

- [ ] **Step 3: Obs-faithfulness (only if stale)**

If the last obs-faithfulness run predates the current soma23 port, run the suite on Genesis; otherwise reuse rsi_v1's PASS (rig/env unchanged). Hard stop on any FAIL. Record which applied.

---

## Task 4: Launch the training run + config-wired assert

**Files:** none (produces `runs/stand_short_probe_idle_hands_on_back_rsi_v2/`).

- [ ] **Step 1: Launch (500 epochs, from scratch)**

Run:

```bash
source .venv_wsl/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH

python tools/train/launch_stand_short_probe.py \
  --stand-motion runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt \
  --experiment-module configs.experiment.mimic_stand_rsi_wide \
  --experiment-name stand_short_probe_idle_hands_on_back_rsi_v2 \
  --num-envs 1024 \
  --num-steps 32 \
  --batch-size 16384
```

Expected: preflight passes; training runs to completion; the launcher's built-in post-run assert confirms `num_steps==32` and exactly 500 epochs. This is a long run — background it and monitor.

- [ ] **Step 2: Config-wired assert on `resolved_configs.pt`**

Run:

```bash
python -c "
import torch
c = torch.load('runs/stand_short_probe_idle_hands_on_back_rsi_v2/resolved_configs.pt', weights_only=False)
rn = c['robot'].reset_noise
assert list(rn.root_rot_noise) == [0.2, 0.1, 0.2], rn.root_rot_noise
for f in ('dof_pos_noise','dof_vel_noise','root_pos_noise','root_vel_noise','root_ang_vel_noise'):
    assert float(getattr(rn, f)) == 0.0, (f, getattr(rn, f))
a = c['agent']
assert a.num_steps == 32
assert a.training_max_steps == 16384000
print('config-wired OK')
"
```

Expected: `config-wired OK`. Hard stop if any assert fails (resume ignores overrides — a mismatch means the run is invalid).

---

## Task 5: Post-training gate ladder (execute in order, hard stop on obvious failure)

Record artifacts under `runs/eval/stand_short_probe_idle_hands_on_back_rsi_v2/`.

- [ ] **Step 1: Training-quality (advisory)**

Run: `python tools/eval/check_training_quality.py --run-dir runs/stand_short_probe_idle_hands_on_back_rsi_v2`
Pass signal: `eval/gt_error/mean` slope solved; `critic/explained_variance` healthy. **Watch for clean-tracking regression** (wider RSI too aggressive → rise-then-plateau above rsi_v1's 0.067).

- [ ] **Step 2: Deterministic eval**

Run: `python tools/eval/eval_checkpoint.py --checkpoint runs/stand_short_probe_idle_hands_on_back_rsi_v2/last.ckpt --simulator genesis --out-dir runs/eval/stand_short_probe_idle_hands_on_back_rsi_v2`
Pass signal (min criteria): `eval/gt_error/mean` ≤ 0.45 m; `eval/success_rate` = 1.0; clean gt ≲ 0.12 m (not materially worse than rsi_v1 0.067).

- [ ] **Step 3: Policy visual**

Run: `python tools/eval/render_policy.py --checkpoint runs/stand_short_probe_idle_hands_on_back_rsi_v2/last.ckpt --out-dir runs/eval/stand_short_probe_idle_hands_on_back_rsi_v2/visual`
Pass signal: human review — upright idle; no plank topple; arms-on-back acceptable. Record verdict (human gate, cannot be auto-closed).

- [ ] **Step 4: Margin eval**

Run: `python tools/eval/eval_margin.py --checkpoint runs/stand_short_probe_idle_hands_on_back_rsi_v2/last.ckpt --out-dir runs/eval/stand_short_probe_idle_hands_on_back_rsi_v2/margin --simulator genesis --render-worst`
Pass signal: `kick_frame: reference_body`; clean δ=0 reproduces det-eval; read roll ±10° recovery.
**Stretch criterion (the point of the run):** roll ±10° both signs success 1.0, gt < 0.45 m. **Progress-signal check:** roll/pitch ±5° and pitch ±10° must still recover (no rotation of the failure).

---

## Task 6: Ledger row + margin side-by-side read

**Files:**
- Modify: `docs/run-ledger.md`

- [ ] **Step 1: Add the ledger row + Decisions block**

Append a `stand_short_probe_idle_hands_on_back_rsi_v2` row to the table and a Decisions block stating: single-variable = roll component of `root_rot_noise` (0.1→0.2); clean-tracking comparison vs rsi_v1; margin basin side-by-side (roll ±5°/±10° both signs, worst condition); whether the roll-support hypothesis is confirmed; Phase 2 still unclaimed unless the stretch margin criterion is met. Cite artifacts and this spec/plan.

- [ ] **Step 2: Record the rsi_v1 visual-gate pass (housekeeping)**

Update the `stand_short_probe_idle_hands_on_back_rsi_v1` row/Decisions to reflect the human visual gate PASSED (2026-07-14), replacing "human review pending".

- [ ] **Step 3: Commit**

```bash
git add docs/run-ledger.md
git commit -m "docs: ledger row for stand_short_probe_idle_hands_on_back_rsi_v2"
```

---

## Self-Review

- **Spec coverage:** locked decisions → Tasks 1–2 (wiring), Task 4 Step 1 (launch command, run id, module, epochs); pre-training gates → Task 3; held-out margin guarantee → Task 5 Step 4; post-training gates → Task 5; success criteria (min #1–5, stretch #6–7) → Task 5 Steps 2–4; ledger → Task 6. No gaps.
- **Single-variable discipline:** only the roll component changes; the refactor is behavior-preserving (Task 1 Step 4 runs the full rsi_v1 test module as the guard); baseline `mimic_stand.py` and its test untouched.
- **Placeholder scan:** every code/command step shows exact content and expected output; no TBD/TODO.
- **Type consistency:** `make_configure_robot_and_simulator(root_rot_noise)` defined in Task 1 Step 3, imported and used identically in Task 2 Step 3; `STAND_INIT_ROOT_ROT_NOISE_WIDE=[0.2,0.1,0.2]` consistent across Task 2, Task 3 Step 2, Task 4 Step 2.
