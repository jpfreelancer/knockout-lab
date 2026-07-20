# Locomotion Walk — M1 (single-clip BeyondMimic) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train and gate a deployable `soma23` policy that tracks a single BONES-SEED walk clip on Genesis using the BeyondMimic recipe verbatim, and land the reusable config/profile/eval scaffolding the rest of Phase 3 will use.

**Architecture:** Reuse Stand's *composition pattern*, not its dirt. Extract shared probe-runtime helpers and a single Genesis-integration home; add `locomotion_readiness_v1` (thresholds *inherited* via `dataclasses.replace`); compose `mimic_walk` from `mlp_bm_l2c2.py` verbatim; generalize the short-probe launcher and eval CLIs so they are phase-agnostic; prove BeyondMimic-on-`soma23` wiring with real checks (config + Genesis), not by overloading obs-faithfulness. Then convert + advisory-admit one walk clip, run the M1 short probe, and gate it post-training (deterministic eval + training-quality + existing orientation-kick margin harness + human visual), closing with a run-ledger row.

**Tech Stack:** Python, PyTorch, ProtoMotions (pinned `d85bc21`, vendored under `third_party/ProtoMotions`, used pristine), Genesis (`genesis-world==1.0.0`), MuJoCo (visual oracle only), pytest.

## Global Constraints

- **BeyondMimic recipe used VERBATIM** — no reward coef/shape edits; `mimic_walk` only *composes* runtime config and *selects* a gate profile (`CLAUDE.md` Technical non-negotiables; clean-code single-source-of-truth).
- **No reward hand-tuning as a performance lever** — no `alive`/uprightness/`lin_vel_z`/gait shaping terms. A flat metric → diagnose the layer, never retune reward.
- **Real backend is Genesis**; every physics/eval gate runs on Genesis and asserts the backend. MuJoCo is the visual oracle only.
- **Genesis sim params:** `fps=60, decimation=2, substeps=2` (120 Hz physics / 60 Hz control) — the `soma23` robot_config default; never IsaacLab's 120/4.
- **Clean-code / no dirty scaffolding (non-negotiable for this plan):**
  - **Single source of truth** — thresholds, epoch math, Genesis workarounds, and CLI defaults each live in one home; experiment modules *select* or *compose*, they do not restate.
  - **No new monkeypatches.** The existing Genesis contact-buf RobotState wrap stays in `knockout/protomotions_ext/genesis_runtime.py` (the one documented integration home). Do not add per-experiment patches, import-time side effects beyond a single shared `ensure_genesis_integration()` call, or silent remaps of G1→`soma23` body names.
  - **No import-time logic in experiment modules** beyond that one shared ensure call (required because pristine `train_agent.py` has no knockout hook — document the WHY on the ensure function, not in every experiment).
  - **No stand-named APIs for walk.** Launcher flag is `--motion-file`; digest artifact is `motion.sha256`. Eval CLI defaults come from `gate_profiles`, never from `configs.experiment.mimic_stand`.
  - **Gates prove what they claim.** Obs-faithfulness ≠ BeyondMimic wiring. Do not treat a green unrelated suite as evidence for a different assumption.
- **Env activation (every command):** `source .venv_wsl/bin/activate`. Genesis GPU needs `LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH` (persisted in the venv activate). Headless MuJoCo render: `MUJOCO_GL=osmesa`. Genesis's own OSMesa offscreen render fails on this WSL2 — render via the MuJoCo oracle only.
- **Config-wired discipline:** any changed knob must land in `resolved_configs.pt` (resume ignores `--overrides`); the launcher asserts this.
- **One run at a time; one attributable variable per run.** Each training run ends with a `docs/run-ledger.md` row citing Genesis evidence.
- **Tests:** `python -m pytest tests/...`.
- **Plan-altering findings:** STOP and surface to the user — never silently remap, weaken a gate, or substitute a different backend.

## Scope

**In this plan (M1):** clean scaffolding (Tasks 1–5), one walk clip converted + advisory-admitted (Task 6), M1 short probe + correctly scoped pre-run gates (Task 7), post-training gates + ledger row (Task 8). M1 pass = deployable single-walk-clip tracking + human visual + a measured recovery margin (via the existing orientation-kick harness).

**Explicit follow-up plans (NOT in this plan):**
- **Full gait margin harness** — phase-sampled perturbation, fore-aft linear shove, re-convergence-window metric (spec `2026-07-16-locomotion-walk-run-training-design.md` §5). Deferred because the env's motion-time/phase reset API and the shove frame/calibration are unverified; implementing them now would require fabricating unconfirmed APIs. M1 uses the existing, verified `reference_body` orientation-kick harness for its margin read.
- **M2 — velocity/heading conditioning** across a walk+run+turn MotionLib (the true Phase-3 exit).

---

### Task 1: `locomotion_readiness_v1` gate profile (inherit thresholds)

**Files:**
- Modify: `knockout/eval/gate_profiles.py`
- Test: `tests/eval/test_gate_profiles.py`

**Interfaces:**
- Consumes: `GateProfile`, `STAND_READINESS_V1`, `get_profile`.
- Produces: `LOCOMOTION_READINESS_V1` via `dataclasses.replace` (thresholds not restated), registered in `_PROFILES`.

**Rationale (record in the module):** thresholds are identical to `stand_readiness_v1` because the rig is unchanged — the `gt_error` bar is set by the rig's characteristic length-scale, not by the phase, so it is *inherited*, not re-picked as a lever. A separate profile id exists so (a) a future locomotion-specific threshold change never retro-affects stand, and (b) walk-clip admission provenance carries its own `gate_version` tag.

- [ ] **Step 1: Write the failing test**

Add to `tests/eval/test_gate_profiles.py`:

```python
def test_locomotion_profile_registered():
    from knockout.eval.gate_profiles import LOCOMOTION_READINESS_V1
    assert get_profile("locomotion_readiness_v1") is LOCOMOTION_READINESS_V1


def test_locomotion_profile_frozen():
    from knockout.eval.gate_profiles import LOCOMOTION_READINESS_V1
    with pytest.raises(dataclasses.FrozenInstanceError):
        LOCOMOTION_READINESS_V1.explained_variance_min = 1.0


def test_locomotion_profile_inherits_stand_thresholds():
    from knockout.eval.gate_profiles import LOCOMOTION_READINESS_V1, STAND_READINESS_V1
    assert LOCOMOTION_READINESS_V1.gate_version == "locomotion_readiness_v1"
    assert LOCOMOTION_READINESS_V1.explained_variance_min == STAND_READINESS_V1.explained_variance_min
    assert (
        LOCOMOTION_READINESS_V1.tracking_offbaseline_gt_error_max
        == STAND_READINESS_V1.tracking_offbaseline_gt_error_max
    )
    assert LOCOMOTION_READINESS_V1.action_std_drift_max == STAND_READINESS_V1.action_std_drift_max
    assert LOCOMOTION_READINESS_V1.kl_max_per_dim == STAND_READINESS_V1.kl_max_per_dim
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/eval/test_gate_profiles.py::test_locomotion_profile_registered -v`
Expected: FAIL with `ImportError: cannot import name 'LOCOMOTION_READINESS_V1'`.

- [ ] **Step 3: Write minimal implementation**

In `knockout/eval/gate_profiles.py`, after `STAND_READINESS_V1` (import `dataclasses` if not already):

```python
LOCOMOTION_READINESS_V1 = dataclasses.replace(
    STAND_READINESS_V1,
    gate_version="locomotion_readiness_v1",
)

_PROFILES = {
    STAND_READINESS_V1.gate_version: STAND_READINESS_V1,
    LOCOMOTION_READINESS_V1.gate_version: LOCOMOTION_READINESS_V1,
}
```

Do **not** restate the numeric literals. (Replace the existing single-entry `_PROFILES` dict.)

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/eval/test_gate_profiles.py -v`
Expected: PASS (all cases, including the pre-existing ones).

- [ ] **Step 5: Commit** *(only if the repo is a git repo; otherwise skip — this workspace is currently not one)*

```bash
git add knockout/eval/gate_profiles.py tests/eval/test_gate_profiles.py
git commit -m "feat(eval): add locomotion_readiness_v1 via inherited stand thresholds"
```

---

### Task 2: Shared probe runtime + single Genesis integration home

Extract the duplicated Stand scaffolding so `mimic_walk` does not become a third copy, and so Genesis workarounds have one home.

**Files:**
- Create: `configs/experiment/probe_runtime.py`
- Modify: `knockout/protomotions_ext/genesis_runtime.py` (add terrain coercion helper; keep contact-buf shim here)
- Modify: `configs/experiment/mimic_stand.py` (consume shared helpers; drop local copies)
- Test: `tests/train/test_probe_runtime.py`
- Test: update `tests/train/test_mimic_stand_experiment.py` if imports change (behavior must stay identical)

**Interfaces:**
- `probe_runtime.py` produces: `SHORT_PROBE_EPOCHS`, `EVAL_METRICS_EVERY`, `training_max_steps_for_epochs(...)`, `build_train_overrides(...)`.
- `genesis_runtime.py` produces: `ensure_genesis_integration()` (idempotent contact-buf wrap — the existing shim), `terrain_with_ndarray_proportions(tc) -> TerrainConfig` (Genesis `.sum()` upstream bug workaround — one place).
- `mimic_stand.py` re-exports probe runtime symbols and uses `terrain_with_ndarray_proportions`; calls `ensure_genesis_integration()` once via the shared helper (not a local reimplementation).

**WHY `ensure_genesis_integration` is called from experiment modules:** pristine `train_agent.py` has no knockout extension point; the train subprocess imports the experiment module. Document that WHY on `ensure_genesis_integration` only. Do not re-document it in every experiment body, and do not invent a second monkeypatch site.

- [ ] **Step 1: Write failing tests for the shared probe runtime**

Create `tests/train/test_probe_runtime.py`:

```python
from configs.experiment import probe_runtime as rt


def test_epoch_math_is_exact_inverse():
    tms = rt.training_max_steps_for_epochs(500, 1024, 32, 1)
    assert tms // 1024 // 32 == 500


def test_build_overrides_wires_epoch_and_eval_cadence():
    ov = rt.build_train_overrides(1024, 32, 1)
    assert any(o.startswith("agent.training_max_steps=") for o in ov)
    assert "agent.num_steps=32" in ov
    assert f"agent.evaluator.eval_metrics_every={rt.EVAL_METRICS_EVERY}" in ov
```

- [ ] **Step 2: Run to verify fail**

Run: `python -m pytest tests/train/test_probe_runtime.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'configs.experiment.probe_runtime'`.

- [ ] **Step 3: Implement `probe_runtime.py`**

Move the epoch/override constants and functions out of `mimic_stand.py` unchanged (same values: `SHORT_PROBE_EPOCHS = 500`, `_EVAL_METRICS_EVERY_CAP = 50`, etc.).

- [ ] **Step 4: Add `terrain_with_ndarray_proportions` to `genesis_runtime.py`**

```python
def terrain_with_ndarray_proportions(terrain_cfg: TerrainConfig) -> TerrainConfig:
    """GenesisSimulator._add_terrain calls .sum() on terrain_proportions;
    list proportions raise. Coerce once here — never in each experiment."""
    terrain_cfg.terrain_proportions = np.asarray(terrain_cfg.terrain_proportions)
    return terrain_cfg
```

Keep `ensure_genesis_integration` as the public name (rename from `apply_genesis_integration_shims` **or** keep the old name as a thin alias that calls the new one — one implementation). Do not import harness privates from new call sites; the existing wrap of `_patch_genesis_contact_buf_return_type` stays inside this module only.

- [ ] **Step 5: Migrate `mimic_stand.py`**

- Import probe-runtime symbols and re-export them (so `mimic_stand_rsi*` and existing tests keep working).
- Replace local terrain body with a call to `terrain_with_ndarray_proportions(...)`.
- Replace `apply_genesis_integration_shims()` with `ensure_genesis_integration()` (or alias).
- Delete duplicated epoch/override function bodies from `mimic_stand.py`.

- [ ] **Step 6: Confirm stand tests still pass**

Run: `python -m pytest tests/train/test_probe_runtime.py tests/train/test_mimic_stand_experiment.py tests/train/test_mimic_stand_rsi_experiment.py tests/train/test_mimic_stand_rsi_wide_experiment.py -v`
Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add configs/experiment/probe_runtime.py configs/experiment/mimic_stand.py \
  knockout/protomotions_ext/genesis_runtime.py \
  tests/train/test_probe_runtime.py
git commit -m "refactor(experiment): share probe runtime and Genesis terrain coercion"
```

---

### Task 3: BeyondMimic-on-`soma23` wiring check (config level, full §7)

**Files:**
- Create: `tests/train/test_beyondmimic_soma23_wiring.py`

**Interfaces:**
- Consumes: `configs.robot.soma23.soma23_robot_config`; `mlp_bm_l2c2.configure_robot_and_simulator`; `protomotions.envs.action.make_bm_pd_action_config`; `abstract_names_to_body_names` / post-`update_fields` `contact_bodies`.
- Produces: pre-run faithfulness tests that the recipe's robot-side assumptions resolve on `soma23` **and** that resolved names exist on the MJCF-derived `kinematic_info`.

**Note:** This is config-level only. The Genesis env construction check is Task 7 Step 2 — do not claim this task proves simulator-side DR/push. If any assertion fails, STOP and surface (recipe authored for G1; do not silently remap).

- [ ] **Step 1: Write the failing / faithfulness tests**

Create `tests/train/test_beyondmimic_soma23_wiring.py`:

```python
"""Pre-run faithfulness: BeyondMimic robot-side wiring resolves on soma23.

Design §7: foot contact groups, torso anchor, BM PD action config.
Resolved body names must be ⊆ kinematic_info.body_names (MJCF truth).
Do not silently remap G1 names onto soma23."""
import argparse

from configs.robot.soma23 import soma23_robot_config
from examples.experiments.mimic.mlp_bm_l2c2 import configure_robot_and_simulator
from protomotions.envs.action import make_bm_pd_action_config
from protomotions.simulator.base_simulator.config import SimulatorConfig


def _body_names(robot_cfg):
    return set(robot_cfg.kinematic_info.body_names)


def test_beyondmimic_required_common_names_resolve_to_mjcf_bodies():
    robot_cfg = soma23_robot_config()
    bodies = _body_names(robot_cfg)
    for key in (
        "all_left_foot_bodies",
        "all_right_foot_bodies",
        "torso_body_name",
    ):
        names = robot_cfg.common_naming_to_robot_body_names[key]
        assert names, f"soma23 missing common_naming key {key}"
        missing = [n for n in names if n not in bodies]
        assert not missing, f"{key} names not in MJCF body list: {missing}"


def test_beyondmimic_configure_resolves_contact_bodies_on_soma23():
    robot_cfg = soma23_robot_config()
    # Minimal simulator config shell — configure_robot_and_simulator mutates
    # robot_cfg.contact_bodies + domain_randomization; it must not KeyError.
    simulator_cfg = SimulatorConfig()
    configure_robot_and_simulator(robot_cfg, simulator_cfg, argparse.Namespace())
    bodies = _body_names(robot_cfg)
    missing = [n for n in robot_cfg.contact_bodies if n not in bodies]
    assert not missing, f"contact_bodies not in MJCF: {missing}"
    com_bodies = simulator_cfg.domain_randomization.center_of_mass.body_names
    missing_com = [n for n in com_bodies if n not in bodies]
    assert not missing_com, f"COM DR bodies not in MJCF: {missing_com}"


def test_beyondmimic_pd_action_config_builds_for_soma23():
    robot_cfg = soma23_robot_config()
    action_cfg = make_bm_pd_action_config(robot_cfg)
    assert action_cfg is not None
```

Adjust `SimulatorConfig()` construction if the vendored signature requires fields — use the same minimal construction Stand/eval already use; if that is plan-altering, STOP and surface.

- [ ] **Step 2: Run tests**

Run: `python -m pytest tests/train/test_beyondmimic_soma23_wiring.py -v`
Expected: PASS if `soma23` already satisfies the recipe (intended), or FAIL/ERROR with an exact mismatch — in which case STOP and surface; do not remap.

- [ ] **Step 3: Commit**

```bash
git add tests/train/test_beyondmimic_soma23_wiring.py
git commit -m "test(train): BeyondMimic-on-soma23 wiring resolves to MJCF bodies"
```

---

### Task 4: `configs/experiment/mimic_walk.py` (BeyondMimic composition)

**Files:**
- Create: `configs/experiment/mimic_walk.py`
- Test: `tests/train/test_mimic_walk_experiment.py`

**Interfaces:**
- Consumes: `mlp_bm_l2c2` symbols; `probe_runtime`; `genesis_runtime.ensure_genesis_integration` + `terrain_with_ndarray_proportions`.
- Produces: `GATE_PROFILE = "locomotion_readiness_v1"`, re-exported recipe + probe-runtime symbols. Same public surface the launcher expects (`GATE_PROFILE`, `SHORT_PROBE_EPOCHS`, `build_train_overrides`, `training_max_steps_for_epochs`, recipe callables).

- [ ] **Step 1: Write the failing test**

Create `tests/train/test_mimic_walk_experiment.py`:

```python
import argparse
import numpy as np
from configs.experiment import mimic_walk


def test_selects_locomotion_gate_profile():
    assert mimic_walk.GATE_PROFILE == "locomotion_readiness_v1"


def test_reexports_beyondmimic_recipe_symbols_verbatim():
    from examples.experiments.mimic import mlp_bm_l2c2
    assert mimic_walk.agent_config is mlp_bm_l2c2.agent_config
    assert mimic_walk.env_config is mlp_bm_l2c2.env_config
    assert mimic_walk.configure_robot_and_simulator is mlp_bm_l2c2.configure_robot_and_simulator
    assert mimic_walk.apply_inference_overrides is mlp_bm_l2c2.apply_inference_overrides


def test_probe_runtime_reexported_not_redefined():
    from configs.experiment import probe_runtime as rt
    assert mimic_walk.training_max_steps_for_epochs is rt.training_max_steps_for_epochs
    assert mimic_walk.build_train_overrides is rt.build_train_overrides
    assert mimic_walk.SHORT_PROBE_EPOCHS == rt.SHORT_PROBE_EPOCHS


def test_terrain_proportions_are_ndarray():
    tc = mimic_walk.terrain_config(argparse.Namespace())
    assert isinstance(tc.terrain_proportions, np.ndarray)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/train/test_mimic_walk_experiment.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'configs.experiment.mimic_walk'`.

- [ ] **Step 3: Write minimal implementation**

Create `configs/experiment/mimic_walk.py`:

```python
"""BeyondMimic locomotion experiment: composition home for training runtime.

Reward recipe is vendored examples/experiments/mimic/mlp_bm_l2c2.py VERBATIM
(heading-invariant, region-weighted sigma tracking; RSI + DR + push ship
INSIDE the recipe — see spec 2026-07-16-locomotion-walk-run-training-design.md
§3). Thresholds live in a gate profile this module only SELECTS. Probe epoch
math lives in probe_runtime. Genesis integration lives in genesis_runtime.
Sim params (fps/decimation/substeps) live in soma23 robot_config — not here."""
from __future__ import annotations

import argparse

from protomotions.components.terrains.config import TerrainConfig

from examples.experiments.mimic.mlp_bm_l2c2 import (
    agent_config,
    apply_inference_overrides,
    configure_robot_and_simulator,
    env_config,
    motion_lib_config,
    scene_lib_config,
    terrain_config as _bm_terrain_config,
)

from configs.experiment.probe_runtime import (  # noqa: F401 — launcher public surface
    EVAL_METRICS_EVERY,
    SHORT_PROBE_EPOCHS,
    build_train_overrides,
    training_max_steps_for_epochs,
)
from knockout.protomotions_ext.genesis_runtime import (
    ensure_genesis_integration,
    terrain_with_ndarray_proportions,
)

ensure_genesis_integration()

GATE_PROFILE = "locomotion_readiness_v1"


def terrain_config(args: argparse.Namespace) -> TerrainConfig:
    return terrain_with_ndarray_proportions(_bm_terrain_config(args))
```

No duplicated epoch math. No local numeric threshold restatement. No local contact-buf patch.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/train/test_mimic_walk_experiment.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add configs/experiment/mimic_walk.py tests/train/test_mimic_walk_experiment.py
git commit -m "feat(experiment): mimic_walk composes BeyondMimic via shared runtime"
```

---

### Task 5: Phase-agnostic launcher + eval CLI gate-profile defaults

**Files:**
- Rename/generalize: `tools/train/launch_stand_short_probe.py` → `tools/train/launch_short_probe.py`
- Compat shim: leave `tools/train/launch_stand_short_probe.py` as a thin re-export of `launch_short_probe` (no duplicated logic) so old docs/commands still work
- Modify: `tools/eval/eval_checkpoint.py`, `tools/eval/eval_margin.py`, `tools/eval/check_training_quality.py`
- Tests: `tests/train/test_launch_short_probe.py`, `tests/train/test_launch_experiment_module.py`, `tests/eval/test_cli_tools.py` (update imports/flag names)

**Interfaces:**
- Launcher: `--motion-file` (required); `--stand-motion` accepted as deprecated alias that sets the same value. Writes `motion.sha256` (not `stand_motion.sha256`). Help text says "short probe", not "stand".
- Eval CLIs: `--gate-profile` default = `STAND_READINESS_V1.gate_version` (or the string `"stand_readiness_v1"`) imported from `knockout.eval.gate_profiles` — **never** from `configs.experiment.mimic_stand`.

- [ ] **Step 1: Generalize the launcher**

In `launch_short_probe.py` (moved from stand-named module):

- `--motion-file` required (or required unless `--stand-motion` provided).
- Accept `--stand-motion` as alias for one release of docs compatibility; do not write stand-named digests.
- Replace `stand_motion` locals with `motion_file`.
- Write `(run_dir / "motion.sha256").write_text(...)`.
- Call `ensure_genesis_integration()` is **not** needed in the parent process (train is a subprocess that imports the experiment); do not double-patch in the launcher unless a local preflight builds a Genesis env.

Update tests that import `launch_stand_short_probe` to import `launch_short_probe` (or keep importing the compat shim).

- [ ] **Step 2: Decouple eval CLI defaults from `mimic_stand`**

In `eval_checkpoint.py`, `eval_margin.py`, and `check_training_quality.py`:

```python
from knockout.eval.gate_profiles import STAND_READINESS_V1

# ...
parser.add_argument("--gate-profile", default=STAND_READINESS_V1.gate_version)
```

Remove `from configs.experiment.mimic_stand import GATE_PROFILE`. Use `args.gate_profile` everywhere the old `GATE_PROFILE` constant was used.

- [ ] **Step 3: Smoke-check CLI help**

Run:
```bash
source .venv_wsl/bin/activate
python -m tools.train.launch_short_probe --help
python -m tools.eval.eval_checkpoint --help
python -m tools.eval.eval_margin --help
python -m tools.eval.check_training_quality --help
```
Expected: launcher lists `--motion-file`; eval tools list `--gate-profile` with stand default; no import of `mimic_stand` required to show help.

- [ ] **Step 4: Confirm tests**

Run: `python -m pytest tests/train/test_launch_short_probe.py tests/train/test_launch_experiment_module.py tests/eval/test_cli_tools.py -v`
Expected: PASS. Update any tests that asserted `stand_motion.sha256` or hardcoded stand-only flag names.

- [ ] **Step 5: Commit**

```bash
git add tools/train/launch_short_probe.py tools/train/launch_stand_short_probe.py \
  tools/eval/eval_checkpoint.py tools/eval/eval_margin.py \
  tools/eval/check_training_quality.py \
  tests/train/ tests/eval/test_cli_tools.py
git commit -m "refactor(tools): phase-agnostic short-probe launcher and gate-profile defaults"
```

---

### Task 6: Convert + advisory-admit one walk clip (+ ref-contact check)

**Files:**
- Create (artifact): corrected walk MotionLib `.pt` under `runs/walk_probe/<clip_id>/walk_motion.pt` with correction provenance and `gate_version="locomotion_readiness_v1"`.
- Uses: ProtoMotions `data/scripts/convert_soma23_bvh_to_proto.py` (or `convert_soma23_to_proto.py` for `.npy` — operator picks format), `tools/motion/correct_and_admit.py`, `tools/motion/build_probe_motion.py` (existing).

**Interfaces:**
- Produces: `walk_motion.pt` + digest provenance, `admission_passed` recorded — training input for Task 7.
- Also produces evidence that reference contacts exist (BeyondMimic consumes `ref_contact_smooth_window=7`).

**Curation input (human-in-the-loop, by design — pipeline §4.1):** the *identity* of the walk clip (source path / motion stem) is a curation decision the operator provides. Selection criteria: clean forward walk, start/end pose near neutral stance, loopable, single-actor, SOMA-native. Not a code placeholder.

- [ ] **Step 1: Convert a BONES-SEED walk clip to a `soma23` MotionLib**

Operator supplies `<bvh_or_npy_source>`. Exact converter (BVH path shown; use the `.npy` converter if the source is npy):

```bash
source .venv_wsl/bin/activate
cd third_party/ProtoMotions
python data/scripts/convert_soma23_bvh_to_proto.py \
  --input-dir <staged_dir_containing_chosen_walk_bvh> \
  --output-dir ../../runs/walk_probe/<clip_id>/converted
cd ../..
```

Confirm the output is a MotionLib `.pt` (or per-clip `.motion` that `build_probe_motion` / correct_and_admit accept — follow the same staging Stand used). If the converter's CLI flags differ at the pinned commit, STOP and surface the actual `--help`; do not invent flags.

- [ ] **Step 2: Correct + admit under the locomotion gate**

```bash
python -m tools.motion.correct_and_admit \
  --motion-file runs/walk_probe/<clip_id>/converted/<stem>.pt \
  --out-pt runs/walk_probe/<clip_id>/walk_motion.pt \
  --gate-version locomotion_readiness_v1 \
  --device cuda
```

Expected: writes `walk_motion.pt` + provenance; prints admission results. **Advisory** — record failures but do not auto-block (spec D5).

- [ ] **Step 3: Assert reference contacts are present (config/data check for BM)**

```bash
python -c "
from knockout.motion.factory import load_training_motion_lib
from configs.robot.soma23 import soma23_robot_config
from knockout.eval.gate_profiles import LOCOMOTION_READINESS_V1
dof = list(soma23_robot_config().kinematic_info.dof_names)
lib = load_training_motion_lib(
    'runs/walk_probe/<clip_id>/walk_motion.pt', dof,
    device='cpu', gate_version=LOCOMOTION_READINESS_V1.gate_version,
)
# MotionLib contact attribute name: use whatever the factory/harness already read
# (e.g. lib.contacts / per-motion contact tensor). Assert non-None and length >= 7.
contacts = getattr(lib, 'contacts', None) or getattr(lib, 'contact_unique', None)
assert contacts is not None, 'BeyondMimic needs reference contacts (ref_contact_smooth_window=7)'
print('contacts_ok', type(contacts), getattr(contacts, 'shape', None))
"
```

If the attribute path differs, use the same accessor `GenesisEvalSession` / clip-admission already uses — do not invent a new contact channel. FAIL → STOP (pick another clip or fix conversion); do not proceed without contacts.

- [ ] **Step 4: Visual-oracle eyeball (MuJoCo)**

```bash
MUJOCO_GL=osmesa python -m tools.eval.render_motion \
  --motion-file runs/walk_probe/<clip_id>/walk_motion.pt \
  --out-dir runs/walk_probe/<clip_id>/visual
```

Expected: front/side `.mp4` showing a clean walk (no skating, no floor penetration, clean loop seam). Human confirms before proceeding.

- [ ] **Step 5: Record provenance digest**

```bash
python -c "from knockout.motion.provenance import read_provenance; p=read_provenance('runs/walk_probe/<clip_id>/walk_motion.pt'); print(p.gate_version, p.admission_passed, p.corrected_digest)"
```

Expected: `locomotion_readiness_v1 <bool> <sha256>`. Note for the ledger.

- [ ] **Step 6: Commit admission record only** *(not the large `.pt`)*

If an admission JSON/sidecar exists and is small enough for git:

```bash
git add runs/walk_probe/<clip_id>/
git reset HEAD -- 'runs/walk_probe/<clip_id>/*.pt' 'runs/walk_probe/<clip_id>/**/*.mp4' 2>/dev/null || true
git status  # confirm no large binaries staged
git commit -m "chore(motion): admit walk clip <clip_id> under locomotion_readiness_v1"
```

If nothing small to commit, skip the commit and record path + digest in the eventual ledger row only. Do **not** use `|| true` to hide real failures.

---

### Task 7: M1 launch + correctly scoped pre-run gates

**Files:**
- Uses: `tools/train/launch_short_probe.py`, `configs.experiment.mimic_walk`, Task 6 motion.
- Produces: `runs/walk_short_probe_<clip_id>_v1/` (checkpoint, `resolved_configs.pt`, TensorBoard).

**Gate scoping (do not conflate):**

| Check | What it proves | What it does **not** prove |
|---|---|---|
| Task 3 config wiring | BM body names / PD / COM keys resolve on `soma23` MJCF | Genesis env construct, DR runtime |
| Obs-faithfulness suite | Rig/env boundary: quat-once, DOF order, projected-gravity, contact buffer shape | BeyondMimic recipe, foot DR, push |
| Step 2 below | Genesis can construct an env with `mimic_walk` / BM `configure_robot_and_simulator` | Tracking quality |

- [ ] **Step 1: Pre-run — config wiring + experiment composition**

```bash
python -m pytest \
  tests/train/test_beyondmimic_soma23_wiring.py \
  tests/train/test_mimic_walk_experiment.py \
  tests/train/test_probe_runtime.py -v
```
Expected: PASS. (Wiring FAIL → STOP per Task 3.)

- [ ] **Step 2: Pre-run — BeyondMimic Genesis env construct (real backend)**

Add a focused test (preferred) or a one-shot script that:

1. Imports `configs.experiment.mimic_walk` (triggers `ensure_genesis_integration`).
2. Builds a headless Genesis `BaseEnv` (or `GenesisEvalSession` configured with the BM robot contact_bodies / the experiment's `configure_robot_and_simulator`) on device `cuda`.
3. Asserts the backend is Genesis.
4. Tears down cleanly.

Place it in `tests/train/test_beyondmimic_soma23_genesis_construct.py` (or extend the wiring module with a `pytest.mark.genesis` case). **Do not** fold this into `test_obs_faithfulness_suite.py`.

```bash
source .venv_wsl/bin/activate
LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH \
python -m pytest tests/train/test_beyondmimic_soma23_genesis_construct.py -v
```

Expected: PASS. FAIL → STOP and surface (foot groups / friction / COM / push DR construct path).

- [ ] **Step 3: Pre-run — obs-faithfulness regression (rig boundary only)**

```bash
LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH \
python -m pytest tests/eval/test_obs_faithfulness_suite.py -v
```

Expected: PASS. Label in the ledger/notes as **regression of the Stand rig/env boundary**, not as BeyondMimic validation.

- [ ] **Step 4: Launch the M1 short probe**

```bash
source .venv_wsl/bin/activate
LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH \
python -m tools.train.launch_short_probe \
  --experiment-module configs.experiment.mimic_walk \
  --experiment-name walk_short_probe_<clip_id>_v1 \
  --motion-file runs/walk_probe/<clip_id>/walk_motion.pt \
  --num-envs 1024 --num-steps 32 --batch-size 16384 --device cuda
```

Expected: preflight loads the motion under `locomotion_readiness_v1`, asserts exactly 500 epochs, runs `train_agent.py` on Genesis, post-run asserts `resolved_configs.pt` has `num_steps=32` and exact-epoch math. Non-zero exit = STOP.

- [ ] **Step 5: Confirm artifacts**

```bash
ls runs/walk_short_probe_<clip_id>_v1/{last.ckpt,resolved_configs.pt,motion.sha256}
```

Expected: all exist.

- [ ] **Step 6: Confirm BeyondMimic agent config resolved (not plain Mimic)**

```bash
python -c "
import torch
from protomotions.agents.ppo.config import PPOAgentConfig
c = torch.load('runs/walk_short_probe_<clip_id>_v1/resolved_configs.pt', weights_only=False)
a = c.get('agent') or c.get('agent_config')
print('num_steps', a.num_steps)
assert isinstance(a, PPOAgentConfig) or a.__class__.__name__ == 'PPOAgentConfig'
assert getattr(a, 'l2c2', None) is not None and a.l2c2.enabled, a
print('l2c2_enabled', a.l2c2.enabled)
"
```

Expected: `num_steps 32`; L2C2 enabled. Prefer the typed/attribute check above over a vague `getattr(..., None) is not None` alone.

---

### Task 8: M1 post-training gates + run-ledger row

**Files:**
- Produces: `runs/eval/walk_short_probe_<clip_id>_v1/{deterministic_eval.json,training_quality.json,margin/margin_report.json,visual/}`; one new row in `docs/run-ledger.md`.

**Interfaces:**
- Consumes: M1 checkpoint (Task 7), generalized eval CLIs (Task 5), `locomotion_readiness_v1` (Task 1).

- [ ] **Step 1: Deterministic eval (deployable policy) on Genesis**

```bash
source .venv_wsl/bin/activate
LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH \
python -m tools.eval.eval_checkpoint \
  --checkpoint runs/walk_short_probe_<clip_id>_v1/last.ckpt \
  --gate-profile locomotion_readiness_v1
```

Expected: writes `deterministic_eval.json`; prints `eval/gt_error/mean` and `eval/success_rate`. **M1 tracking pass:** `eval/gt_error/mean` below `locomotion_readiness_v1.tracking_offbaseline_gt_error_max` (inherited 0.45) with `success_rate` at 1.0.

- [ ] **Step 2: Advisory training-quality gate**

```bash
python -m tools.eval.check_training_quality \
  --run-dir runs/walk_short_probe_<clip_id>_v1 \
  --gate-profile locomotion_readiness_v1
```

Expected: writes `training_quality.json`; prints per-check PASS/FAIL (advisory). Note EV / σ-drift (EV collapse after a solved clip is not a tracking regression — see ledger stand notes).

- [ ] **Step 3: Recovery-margin read (existing orientation-kick harness)**

```bash
LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH \
python -m tools.eval.eval_margin \
  --checkpoint runs/walk_short_probe_<clip_id>_v1/last.ckpt \
  --gate-profile locomotion_readiness_v1 \
  --render-worst
```

Expected: writes `margin/margin_report.json` + worst-condition visual. Full gait-phase harness remains the deferred follow-up plan.

- [ ] **Step 4: Human visual gate (mandatory)**

Review margin/visual (and clean rollout if produced): confirm a **natural walk with no foot-skate**, upright, tracking the reference gait. If video fails despite green metrics → STOP; do not claim M1.

- [ ] **Step 5: Write the run-ledger row + decisions**

Add one row to `docs/run-ledger.md` plus a short Decisions block, citing Genesis evidence: clip id + digest, det `gt_error`/`success_rate`, training-quality reads, margin worst-condition, visual verdict. Record that this run changed **both** clip (idle→walk) and recipe (plain→BeyondMimic) vs the last stand run — a phase-boundary jump, not single-variable — and that RSI/push/DR ship inside the recipe. State the M1 verdict and next step (M2 = separate plan).

```bash
git add docs/run-ledger.md
git commit -m "docs(ledger): walk_short_probe_<clip_id>_v1 M1 result"
```

---

## Self-Review

**Spec coverage (`2026-07-16-locomotion-walk-run-training-design.md`):**
- §2 D1–D6 → scoped as before. ✅
- §3 BeyondMimic verbatim + inherited RSI/DR/push → Task 4. ✅
- §4 infra reuse → Tasks 1–5; launcher **generalized** (not stand-named reuse). ✅
- §5 gait margin → deferred; M1 uses existing harness (Task 8 Step 3). ✅
- §7 BeyondMimic-on-`soma23` → Task 3 (config, full body/COM/PD) + Task 6 Step 3 (ref contacts) + Task 7 Step 2 (Genesis construct). Obs-faithfulness explicitly *not* overloaded. ✅
- §8 combat → out of scope. ✅

**Clean-code / architecture enforcement (this revision):**
- Thresholds inherited via `dataclasses.replace` — not restated. ✅
- Probe epoch math in one module; experiments re-export. ✅
- Genesis contact-buf shim + terrain ndarray coercion in `genesis_runtime` only. ✅
- Eval CLI defaults from `gate_profiles`, not `mimic_stand`. ✅
- Launcher `--motion-file` / `motion.sha256`; stand-named module is a thin compat shim. ✅
- No silent G1→`soma23` remaps; STOP on wiring failure. ✅
- Gates prove what they claim (table in Task 7). ✅

**Placeholder scan:** `<clip_id>` / operator source path in Task 6 are genuine curation inputs (pipeline §4.1). Converter entry point is pinned to `third_party/ProtoMotions/data/scripts/convert_soma23_bvh_to_proto.py` (cwd = ProtoMotions root). Deferred gait harness is an explicit scope boundary.

**Type consistency:** `GATE_PROFILE` / probe-runtime names match the launcher; `--gate-profile` keys match Task 1 registration; `--motion-file` matches Task 5.
