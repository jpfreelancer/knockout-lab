# SOMA-Stack Spike Execution Implementation Plan

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Execute the gate ladder in `docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md` to a real GO/NO-GO verdict: close the one missing probe (self-penetration) in the already-built `knockout/eval/` clip-admission suite, run it for real on Genesis against the shipped BONES-SEED mini clip AND at least one self-converted clip, assess ProtoMotions integration cost, and write up the data-fit/licensing findings — producing the spike's required deliverables (`runs/soma_replay_probe/`, a GO/NO-GO findings doc, a run-ledger entry).

**Architecture:** No new subsystem — this plan extends the eval-gate library already built by `docs/superpowers/plans/2026-07-08-eval-gates-clip-admission-obs-faithfulness-plan.md` (`knockout/eval/harness.py`, `checks/`, `suites/clip_admission.py`, `render.py`, `tools/eval/admit_clips.py`) with the one probe it's missing (self-penetration, extracted from the `soma23` MJCF's own collision geoms — single source of truth), then runs that suite for real against three motion sources: the shipped mini `MotionLib`, a self-converted zero-download Kimodo NPZ sample (mechanical converter proof), and a self-converted raw BONES-SEED BVH clip (the spec's actual data-provenance requirement, gated behind a Bones Studio license click-through only a human can perform). Findings are written to a dedicated spec doc; no training, no new rig, no retargeter.

**Tech Stack:** Python 3.10, PyTorch, vendored ProtoMotions (`third_party/ProtoMotions`, pin `d85bc21`, already cloned and `pip install -e`'d), Genesis (`genesis-world==1.0.0`) as the real backend, MuJoCo (`mujoco>=3.0`) as the render-only FK oracle, `dm_control.mjcf` for MJCF geometry introspection, `huggingface_hub` for the gated BONES-SEED download, `pytest`.

---

## Before you start

- Activate the environment: `source .venv_wsl/bin/activate` (sets `LD_LIBRARY_PATH` for Genesis's CUDA libs). **Already verified working on this machine**: `python -m pytest tests/eval -v` passes 35/35 against the real Genesis backend (`third_party/ProtoMotions` is cloned and pinned at `d85bc21`, confirmed via `git -C third_party/ProtoMotions rev-parse HEAD`). No environment setup work is needed — skip straight to the gate ladder.
- **Naming correction vs. the spike spec:** §6 step 6 names `convert_soma23_to_proto.py` (the `.npy`-pair converter) as *the* converter to exercise on a raw BONES-SEED clip. Confirmed directly against BONES-SEED's own dataset card (`huggingface.co/datasets/bones-studio/seed`): the corpus ships `soma_uniform/bvh/{date}/{name}.bvh` — **BVH, not `.npy` pairs**. The correct converter for a raw BONES-SEED clip is `convert_soma23_bvh_to_proto.py`. `convert_soma23_to_proto.py` (`.npy`) and `convert_soma23_npz_to_proto.py` consume upstream formats BONES-SEED does not publicly ship in (an internal `nova23_proto` pipeline format, and Kimodo's generator output, respectively). This plan uses the NPZ converter only for a zero-download mechanical proof (Task 6) and the BVH converter for the spec-required raw-clip exercise (Task 7).
- All new/changed code lives under `knockout/eval/`, `tools/eval/`, `tests/eval/`, plus one new findings doc and one run-ledger row. **Never edit anything under `third_party/ProtoMotions/`.**
- Run the fast suite at any point: `python -m pytest tests/eval -v`.

---

### Task 1: Self-penetration geometry extraction (`knockout/eval/body_geometry.py`)

Probe #9's catalog pass signal is "no foot-slide/self-penetration beyond bound" — the suite has foot-slide but no self-penetration check yet (confirmed absent from `knockout/eval/checks/clip_kinematics.py` and `suites/clip_admission.py`). Per clean-code's single-source-of-truth rule, body radii and self-collision exclusions must come from the `soma23` MJCF itself, never be hand-restated. This task builds that extraction as a small, pure, Genesis-free module.

**Files:**
- Create: `knockout/eval/body_geometry.py`
- Test: `tests/eval/test_body_geometry.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/eval/test_body_geometry.py
"""body_geometry reads the soma23 MJCF directly -- confirmed values below are
taken from a live read of third_party/ProtoMotions/protomotions/data/assets/mjcf/soma23_humanoid.xml,
not hand-guessed, so a future MJCF edit that changes these will fail this test loudly."""
from knockout.eval.body_geometry import body_bounding_radii, self_collision_exclusion_pairs
from knockout.eval.harness import mjcf_path_from_robot_config, soma23_robot_config


def _mjcf_path() -> str:
    return mjcf_path_from_robot_config(soma23_robot_config())


def test_body_bounding_radii_covers_every_body_with_a_geom():
    radii = body_bounding_radii(_mjcf_path())

    assert radii["Hips"] == 0.08  # sphere, size=[0.08]
    assert radii["Neck1"] == 0.04  # capsule, size=[0.04]
    assert radii["Head"] == 0.105  # box, size=[0.075, 0.075, 0.105] -> max half-extent
    assert len(radii) == 23


def test_self_collision_exclusion_pairs_matches_mjcf_contact_block():
    pairs = self_collision_exclusion_pairs(_mjcf_path())

    assert frozenset(("Hips", "Spine2")) in pairs
    assert frozenset(("RightArm", "Chest")) in pairs
    assert frozenset(("LeftArm", "Spine2")) in pairs
    assert len(pairs) == 12
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/eval/test_body_geometry.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'knockout.eval.body_geometry'`

- [ ] **Step 3: Move `mjcf_path_from_robot_config` from `render.py` to `harness.py`**

It's an asset-path-resolution concern of the robot config, not the MuJoCo render oracle — `body_geometry.py` needs it too, and shouldn't have to import `render.py`'s `mujoco`/`moviepy` dependency chain just to resolve a path.

In `knockout/eval/harness.py`, add near `soma23_robot_config`:

```python
def mjcf_path_from_robot_config(robot_config: RobotConfig) -> str:
    """The one place that joins RobotAssetConfig's root/file-name fields into
    a path -- soma23_robot_config() already rewrites asset_root to an
    absolute path, so this is safe regardless of the calling process's cwd."""
    return os.path.join(robot_config.asset.asset_root, robot_config.asset.asset_file_name)
```

In `knockout/eval/render.py`, remove the now-duplicated function definition (lines 30-35) and change the import line:

```python
from knockout.eval.harness import GenesisEvalSession, mjcf_path_from_robot_config
```

In `tools/eval/admit_clips.py`, change:

```python
from knockout.eval.harness import ClipReplay, soma23_robot_config
from knockout.eval.render import load_mujoco_oracle, mjcf_path_from_robot_config, render_front_and_side
```

to:

```python
from knockout.eval.harness import ClipReplay, mjcf_path_from_robot_config, soma23_robot_config
from knockout.eval.render import load_mujoco_oracle, render_front_and_side
```

- [ ] **Step 4: Run the existing render/CLI tests to confirm the move didn't break anything**

Run: `python -m pytest tests/eval/test_render.py tests/eval/test_cli_tools.py -v`
Expected: PASS (same tests as before, now importing the moved function transitively)

- [ ] **Step 5: Implement `body_geometry.py`**

```python
# knockout/eval/body_geometry.py
"""Self-collision geometry extracted directly from the soma23 MJCF -- body
bounding radii and the rig author's own <contact><exclude> pairs. Single
source of truth per CLAUDE.md: never hand-restate MJCF geometry."""
from __future__ import annotations

from dm_control import mjcf


def body_bounding_radii(mjcf_path: str) -> dict[str, float]:
    """One conservative bounding-sphere radius per body, from its <geom> size:
    sphere/capsule -> size[0] (the radius); box -> the largest half-extent (a
    coarser but conservative proxy for a box's true bounding sphere, matching
    this suite's existing coarse/axis-agnostic precedent, e.g.
    anatomical_limits.py's GENERIC_HINGE_CEILING_RAD)."""
    root = mjcf.from_path(mjcf_path)
    radii: dict[str, float] = {}
    for body in root.find_all("body"):
        if not body.geom:
            continue
        geom = body.geom[0]
        if geom.type == "box":
            radii[body.name] = float(max(geom.size))
        else:
            radii[body.name] = float(geom.size[0])
    return radii


def self_collision_exclusion_pairs(mjcf_path: str) -> set[frozenset[str]]:
    """The MJCF's own <contact><exclude> list -- adjacent-body pairs the rig
    author already decided should never register self-collision (e.g.
    overlapping torso segments at the rest pose)."""
    root = mjcf.from_path(mjcf_path)
    pairs: set[frozenset[str]] = set()
    if root.contact is not None:
        for exclude in root.contact.exclude:
            pairs.add(frozenset((exclude.body1.name, exclude.body2.name)))
    return pairs
```

- [ ] **Step 6: Run the tests to verify they pass**

Run: `python -m pytest tests/eval/test_body_geometry.py -v`
Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add knockout/eval/body_geometry.py knockout/eval/harness.py knockout/eval/render.py tools/eval/admit_clips.py tests/eval/test_body_geometry.py
git commit -m "feat(eval): extract soma23 self-collision geometry from the MJCF"
```

---

### Task 2: Self-penetration check (`knockout/eval/checks/clip_kinematics.py`)

**Files:**
- Modify: `knockout/eval/checks/clip_kinematics.py`
- Test: `tests/eval/test_clip_kinematics.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/eval/test_clip_kinematics.py` (create it if it doesn't already cover this; check the existing file first — it already tests `finite_motion_data`/`bone_length_invariant`/`foot_slide_within_bound`/`load_fidelity_to_reference`, so add alongside):

```python
def test_self_penetration_passes_for_well_separated_bodies():
    from knockout.eval.checks.clip_kinematics import self_penetration_within_bound

    # 3 bodies, 2 frames. Body 0 and 2 are non-adjacent and far apart (1m);
    # body 0-1 is a parent-child pair placed intentionally close (must be
    # excluded, not flagged).
    rigid_body_pos = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [1.0, 0.0, 0.0]],
        ]
    )
    body_names = ["Root", "Child", "Far"]
    parent_indices = [-1, 0, -1]
    body_radii = {"Root": 0.08, "Child": 0.05, "Far": 0.08}

    result = self_penetration_within_bound(
        rigid_body_pos, body_names, parent_indices, body_radii, mjcf_exclude_pairs=set()
    )

    assert result.passed, result.evidence


def test_self_penetration_flags_overlapping_non_adjacent_bodies():
    from knockout.eval.checks.clip_kinematics import self_penetration_within_bound

    # Body 0 ("Root") and body 2 ("Far") are NOT parent-child and NOT in the
    # exclude set, but their centers are 0.05m apart while their radii sum to
    # 0.16m (0.08 + 0.08) -- a clear penetration.
    rigid_body_pos = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.05, 0.0, 0.0]],
        ]
    )
    body_names = ["Root", "Child", "Far"]
    parent_indices = [-1, 0, -1]
    body_radii = {"Root": 0.08, "Child": 0.05, "Far": 0.08}

    result = self_penetration_within_bound(
        rigid_body_pos, body_names, parent_indices, body_radii, mjcf_exclude_pairs=set()
    )

    assert not result.passed
    assert ("Root", "Far") in result.evidence["offending_pairs"] or (
        "Far",
        "Root",
    ) in result.evidence["offending_pairs"]


def test_self_penetration_respects_mjcf_exclude_pairs():
    from knockout.eval.checks.clip_kinematics import self_penetration_within_bound

    # Same overlap as above, but ("Root", "Far") is declared excluded --
    # must not be flagged.
    rigid_body_pos = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.05, 0.0, 0.0]],
        ]
    )
    body_names = ["Root", "Child", "Far"]
    parent_indices = [-1, 0, -1]
    body_radii = {"Root": 0.08, "Child": 0.05, "Far": 0.08}

    result = self_penetration_within_bound(
        rigid_body_pos,
        body_names,
        parent_indices,
        body_radii,
        mjcf_exclude_pairs={frozenset(("Root", "Far"))},
    )

    assert result.passed
```

Make sure `import torch` is already at the top of the test file (it is, per the existing checks tests' style).

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/eval/test_clip_kinematics.py -k self_penetration -v`
Expected: FAIL with `ImportError: cannot import name 'self_penetration_within_bound'`

- [ ] **Step 3: Implement the check**

Append to `knockout/eval/checks/clip_kinematics.py`:

```python
def self_penetration_within_bound(
    rigid_body_pos: torch.Tensor,
    body_names: list[str],
    parent_indices: list[int],
    body_radii: dict[str, float],
    mjcf_exclude_pairs: set[frozenset[str]],
    margin_factor: float = 0.8,
) -> CheckResult:
    """Flags any non-adjacent body pair whose centers come closer than
    margin_factor * (radius_i + radius_j) in any frame. Adjacent pairs
    (parent-child, matching MuJoCo/Genesis's own built-in adjacent-body
    contact exclusion) and the MJCF's own explicit <contact><exclude> pairs
    are never flagged -- those overlaps are expected at the rest pose, not a
    conversion/retargeting defect. margin_factor < 1.0 accounts for this
    check's coarse bounding-sphere approximation of true capsule/box
    geometry (a conservative overestimate of penetration depth, not an exact
    mesh test) -- see body_geometry.py."""
    num_bodies = len(body_names)
    excluded: set[frozenset[str]] = set(mjcf_exclude_pairs)
    for child_idx, parent_idx in enumerate(parent_indices):
        if parent_idx != -1:
            excluded.add(frozenset((body_names[child_idx], body_names[parent_idx])))

    min_clearance = float("inf")
    offending_pairs: list[tuple[str, str]] = []

    for i in range(num_bodies):
        for j in range(i + 1, num_bodies):
            name_i, name_j = body_names[i], body_names[j]
            if frozenset((name_i, name_j)) in excluded:
                continue
            if name_i not in body_radii or name_j not in body_radii:
                continue

            distance = (rigid_body_pos[:, i, :] - rigid_body_pos[:, j, :]).norm(dim=-1)
            bound = margin_factor * (body_radii[name_i] + body_radii[name_j])
            clearance = (distance - bound).min().item()
            min_clearance = min(min_clearance, clearance)

            if clearance < 0.0:
                offending_pairs.append((name_i, name_j))

    return CheckResult(
        name="self_penetration_within_bound",
        passed=len(offending_pairs) == 0,
        backend="none",
        evidence={"offending_pairs": offending_pairs, "min_clearance_m": min_clearance},
        threshold={"margin_factor": margin_factor},
    )
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/eval/test_clip_kinematics.py -k self_penetration -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add knockout/eval/checks/clip_kinematics.py tests/eval/test_clip_kinematics.py
git commit -m "feat(eval): add self-penetration check (probe #9's missing half)"
```

---

### Task 3: Wire self-penetration into the clip-admission suite

**Files:**
- Modify: `knockout/eval/suites/clip_admission.py`
- Modify: `tests/eval/test_clip_admission_suite.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/eval/test_clip_admission_suite.py`:

```python
def test_standing_pose_clip_admission_includes_self_penetration_check(tmp_path):
    motion_file = make_soma23_standing_motion_pt(tmp_path)

    result, _replay = run_clip_admission(
        motion_file=motion_file,
        source_topology=SourceTopology.SOMA_SUBSELECT,
        skip_topology_checks=False,
        run_root=tmp_path / "runs",
    )

    check_names = [c.name for c in result.checks]
    assert "self_penetration_within_bound" in check_names
    assert result.passed, [c for c in result.checks if not c.passed]
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/eval/test_clip_admission_suite.py -k self_penetration -v`
Expected: FAIL (`self_penetration_within_bound` not in check_names)

- [ ] **Step 3: Wire it into the suite**

In `knockout/eval/suites/clip_admission.py`, update the imports:

```python
from knockout.eval.body_geometry import body_bounding_radii, self_collision_exclusion_pairs
from knockout.eval.checks.clip_kinematics import (
    bone_length_invariant,
    finite_motion_data,
    foot_slide_within_bound,
    load_fidelity_to_reference,
    self_penetration_within_bound,
)
from knockout.eval.harness import ClipReplay, GenesisEvalSession, mjcf_path_from_robot_config
```

(replaces the old `from knockout.eval.harness import ClipReplay, GenesisEvalSession` line — `mjcf_path_from_robot_config` is now available from `harness` per Task 1.)

Add the check right after `bone_length_invariant`'s call (still before the Genesis replay, since geometry extraction from the MJCF doesn't need it) — insert after the `result.add(bone_length_invariant(...))` line and before `replay = session.replay_motion(motion_id=0)`:

```python
        mjcf_path = mjcf_path_from_robot_config(session.env.robot_config)
        body_radii = body_bounding_radii(mjcf_path)
        mjcf_exclude_pairs = self_collision_exclusion_pairs(mjcf_path)
```

Then, after the `replay = session.replay_motion(motion_id=0)` line (replay must exist first — the check needs the replayed trajectory, not the raw clip, since it must catch a defect Genesis's own FK would reproduce faithfully), add:

```python
        result.add(
            self_penetration_within_bound(
                replay.rigid_body_pos,
                kinematic_info.body_names,
                kinematic_info.parent_indices,
                body_radii,
                mjcf_exclude_pairs,
            )
        )
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `python -m pytest tests/eval/test_clip_admission_suite.py -v`
Expected: PASS (all tests in the file, including the new one and the 3 pre-existing ones)

- [ ] **Step 5: Run the full eval test suite to confirm nothing regressed**

Run: `python -m pytest tests/eval -v`
Expected: PASS (all tests, one more than before Task 1)

- [ ] **Step 6: Commit**

```bash
git add knockout/eval/suites/clip_admission.py tests/eval/test_clip_admission_suite.py
git commit -m "feat(eval): wire self-penetration into the clip-admission suite"
```

---

### Task 4: Gate 1a — real Genesis admission + render on the shipped mini clip

The empirical core, cheapest slice first: the eval tooling already exists (Tasks 1-3 just closed its one gap) and the shipped `MotionLib` needs no download. This is the first real (non-synthetic-fixture) run of the suite.

**Files:**
- Modify: `tools/eval/admit_clips.py` (add `--run-root`, needed so the deliverable JSON lands under `runs/soma_replay_probe/` instead of the suite's own default `runs/eval/`)
- Test: `tests/eval/test_cli_tools.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/eval/test_cli_tools.py`:

```python
def test_admit_clips_cli_run_root_overrides_default_eval_dir(tmp_path, monkeypatch):
    motion_file = make_soma23_standing_motion_pt(tmp_path)
    run_root = tmp_path / "custom_run_root"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "admit_clips.py",
            "--motion-file",
            motion_file,
            "--source-topology",
            "soma_subselect",
            "--run-root",
            str(run_root),
        ],
    )

    assert admit_clips_main() == 0
    assert list(run_root.glob("clip_admission_*/result.json"))
    assert not (tmp_path / "runs" / "eval").exists()
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m pytest tests/eval/test_cli_tools.py -k run_root -v`
Expected: FAIL with `unrecognized arguments: --run-root`

- [ ] **Step 3: Add the `--run-root` CLI flag**

In `tools/eval/admit_clips.py`, add the argument after `--device`:

```python
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--run-root",
        type=Path,
        default=None,
        help="Directory the suite's result.json is written under (default: runs/eval/).",
    )
```

Update the `run_clip_admission` call to pass it through:

```python
    result, replay = run_clip_admission(
        motion_file=args.motion_file,
        source_topology=SourceTopology(args.source_topology),
        skip_topology_checks=args.skip_topology_checks,
        device=args.device,
        run_root=args.run_root,
    )
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `python -m pytest tests/eval/test_cli_tools.py -v`
Expected: PASS (all tests in the file)

- [ ] **Step 5: Commit the CLI change**

```bash
git add tools/eval/admit_clips.py tests/eval/test_cli_tools.py
git commit -m "feat(eval): add --run-root to admit_clips CLI for spike deliverables"
```

- [ ] **Step 6: Run the real Gate-1a admission against the shipped mini clip**

```bash
python -m tools.eval.admit_clips \
  --motion-file third_party/ProtoMotions/data/motion_for_trackers/soma23_bones_seed_mini.pt \
  --source-topology soma_subselect \
  --run-root runs/soma_replay_probe/shipped_mini \
  --render-dir runs/soma_replay_probe/shipped_mini/render
```

Expected: exits 0, prints `clip_admission: PASSED`, and every check line (including the new `self_penetration_within_bound`) prints `[PASS]`. This replays motion index 0 of the 61-motion mini `MotionLib` (`run_clip_admission` always replays `motion_id=0` — confirmed in `suites/clip_admission.py`). If any check FAILS, do not silently retry with a different motion index or loosen a threshold — record the failing check's `evidence`/`threshold` verbatim in Task 9's findings doc; this is real Gate-1 signal, not a plan step to work around.

- [ ] **Step 7: Copy the shipped MotionLib artifact into the deliverable folder**

Spec §7 requires the source `MotionLib` alongside the probe result:

```bash
cp third_party/ProtoMotions/data/motion_for_trackers/soma23_bones_seed_mini.pt runs/soma_replay_probe/shipped_mini/
```

- [ ] **Step 8: Record the exact result**

```bash
cat runs/soma_replay_probe/shipped_mini/clip_admission_*/result.json
```

Copy the `passed` value and every `checks[].name`/`checks[].passed`/`checks[].evidence` into a scratch note — Task 9 needs this exact data, not a paraphrase.

---

### Task 5: Gate 1b — zero-download mechanical converter proof (Kimodo NPZ)

Confirms the *full pipeline mechanics* (converter → `.motion` file → `MotionLib` load → Genesis replay → suite) work on a self-produced clip, without waiting on the BONES-SEED license click-through (Task 6). This clip is **not** BONES-SEED-provenanced — it does not satisfy spec §6 step 6 by itself (that's Task 6) — but it is a legitimate, real exercise of the converter path and has already surfaced one concrete finding worth recording, not silently fixed.

**Files:** none (this task only runs existing vendored/project tooling and records output — no code changes)

- [ ] **Step 1: Run the shipped Kimodo NPZ example through the converter**

```bash
mkdir -p runs/soma_replay_probe/kimodo_self_converted
cd third_party/ProtoMotions
python data/scripts/convert_soma23_npz_to_proto.py \
  --input-dir data/soma-kimodo-generated/ \
  --output-dir /home/annguyen/src/knockout-lab-v2/runs/soma_replay_probe/kimodo_self_converted \
  --input-fps 30 --output-fps 30 --force-remake
cd /home/annguyen/src/knockout-lab-v2
```

Expected: prints `Saving to .../output.motion`; the file `runs/soma_replay_probe/kimodo_self_converted/output.motion` exists.

- [ ] **Step 2: Run the clip-admission suite against the self-converted clip**

```bash
python -m tools.eval.admit_clips \
  --motion-file runs/soma_replay_probe/kimodo_self_converted/output.motion \
  --source-topology soma_subselect \
  --run-root runs/soma_replay_probe/kimodo_self_converted \
  --render-dir runs/soma_replay_probe/kimodo_self_converted/render
```

**Already verified in this exact worktree during plan preparation** (re-run here to produce the deliverable artifact, not to discover the result for the first time): this clip **fails** admission — `foot_slide_within_bound`, `root_xy_within_foot_stance_hull`, `foot_up_axis_near_vertical`, and `left_right_sides_not_swapped` all fail; `finite_motion_data`, `bone_length_invariant`, `load_fidelity_to_reference`, and `joint_angles_within_generic_ceiling` pass. Exit code will be 1 — **this is expected; do not treat it as a plan failure or attempt to force a pass.**

- [ ] **Step 3: Record the finding, do not fix it in scope**

This is a genuine finding about the shipped Kimodo example clip (or about `left_right_sides_not_swapped`'s sensitivity to it), not a bug in the eval suite itself (the suite's own tests, Tasks 1-3, already confirm the check logic is correct on synthetic fixtures) and not something to patch inside `third_party/ProtoMotions/` (zero-vendor-edits rule) or paper over with a threshold change (that would weaken the check for real BONES-SEED clips too, per `CLAUDE.md` rule 4 — no unilateral workarounds). Copy the full `result.json` (all four failing checks' `evidence`) into the same scratch note as Task 4 Step 8 — Task 9's findings doc records this as a named, unresolved gap: *"the suite correctly caught a real defect in the Kimodo-generated sample; whether it's specific to this one clip or the NPZ conversion path is unconfirmed and out of this spike's scope."*

---

### Task 6: Gate 1c — the spec-required raw BONES-SEED clip (human action required)

This is the spec's actual §6 step 6 requirement: exercise a converter on a **real, raw, SOMASkeleton77-topology BONES-SEED clip** (not the shipped mini `.pt`, not a Kimodo-generated sample). BONES-SEED is gated on Hugging Face behind a Bones Studio license click-through (`huggingface.co/datasets/bones-studio/seed` — confirmed live: *"You need to agree to share your contact information to access this dataset... Log in or Sign Up to review the conditions"*). No credential or automation available to this agent can complete that step — it requires a human with their own HF account to log in and accept the license.

**This task has a human-action step that blocks the rest of it.** Everything after Step 1 is written concretely so it can be executed immediately once Step 1 is done — do not skip ahead and improvise a substitute data source; if this step is not completed, stop here and record Gate 1c as **not executed** (not "worked around") in Task 9's findings doc, per `CLAUDE.md` rule 4.

**Files:** none (only downloads a sample + runs existing vendored/project tooling)

- [ ] **Step 1 (HUMAN ACTION — cannot be automated): obtain HF access**

The user must, with their own Hugging Face account:
1. Visit `https://huggingface.co/datasets/bones-studio/seed`, log in, and accept the BONES-SEED license terms.
2. Generate a read-scoped access token at `https://huggingface.co/settings/tokens`.
3. Provide the token to this environment, e.g. `export HF_TOKEN=hf_...` (or `huggingface-cli login`).

Do not proceed to Step 2 until this is confirmed done (`echo $HF_TOKEN` prints a non-empty value, or `huggingface-cli whoami` succeeds).

- [ ] **Step 2: Download exactly one raw BVH clip + the SOMA Uniform base shape**

Keep the footprint minimal — one clip is sufficient for this gate, not the full corpus (spec §9, out of scope).

```python
from huggingface_hub import HfApi, hf_hub_download

api = HfApi()
files = api.list_repo_files("bones-studio/seed", repo_type="dataset")
bvh_files = [f for f in files if f.startswith("soma_uniform/bvh/") and f.endswith(".bvh")]
print(bvh_files[0])  # pick the first one deterministically

sample_bvh = hf_hub_download(
    repo_id="bones-studio/seed", repo_type="dataset", filename=bvh_files[0],
    local_dir="runs/soma_replay_probe/bones_seed_raw",
)
print(sample_bvh)
```

Expected: prints a path like `runs/soma_replay_probe/bones_seed_raw/soma_uniform/bvh/<date>/<name>.bvh`. If `list_repo_files`/`hf_hub_download` raises a 403/`GatedRepoError`, Step 1's license acceptance has not propagated to this token yet — re-check Step 1, do not retry with a different auth method.

- [ ] **Step 3: Convert it with `convert_soma23_bvh_to_proto.py`**

The BVH converter needs a directory to scan (recursive), so point it at the directory containing just the one downloaded file:

```bash
cd third_party/ProtoMotions
python data/scripts/convert_soma23_bvh_to_proto.py \
  --input-dir /home/annguyen/src/knockout-lab-v2/runs/soma_replay_probe/bones_seed_raw \
  --output-dir /home/annguyen/src/knockout-lab-v2/runs/soma_replay_probe/bones_seed_self_converted \
  --input-fps 120 --output-fps 30 --force-remake
cd /home/annguyen/src/knockout-lab-v2
```

Expected: one `.motion` file under `runs/soma_replay_probe/bones_seed_self_converted/`, mirroring the input's subdirectory structure. If the converter's own `motion_filter.py` quality filter rejects the clip (per the BONES-SEED deep-dive's documented filter behavior — floor-penetration, velocity-spike, or sustained-airborne rejection), it will skip the file rather than error; if that happens, go back to Step 2 and pick the next `bvh_files[i]` instead — this is expected converter behavior, not a bug to route around.

- [ ] **Step 4: Run the clip-admission suite against the self-converted raw clip**

```bash
python -m tools.eval.admit_clips \
  --motion-file runs/soma_replay_probe/bones_seed_self_converted/<path-to-the-.motion-file> \
  --source-topology soma_subselect \
  --run-root runs/soma_replay_probe/bones_seed_self_converted \
  --render-dir runs/soma_replay_probe/bones_seed_self_converted/render
```

- [ ] **Step 5: Record the exact result**

Same discipline as Task 4 Step 8 and Task 5 Step 3 — copy the full `result.json` into the scratch note, whether it passes or fails. This is the spec's actual kill-gate for Gate 1: a genuine self-penetration/foot-slide/handedness failure here (as opposed to Task 5's Kimodo-only finding) is real evidence toward a NO-GO or a documented caveat, not something to loosen a check to pass.

---

### Task 7: Gate 2 — integration-cost write-up

Most of Gate 2's questions are already answered by direct evidence gathered while preparing this plan (re-verify each command below rather than trusting this plan's cached numbers, since a stale re-statement is exactly the failure mode `clean-code.md` warns about).

**Files:** none (produces findings text consumed by Task 9)

- [ ] **Step 1: Re-confirm the pin and install**

```bash
git -C third_party/ProtoMotions rev-parse HEAD
pip show protomotions | grep -E "^(Name|Version|Location)"
```

Expected: `d85bc211ee7ab6cc3cd045609c23a7c6bafb920e`; `protomotions 3.1` installed editable from `third_party/ProtoMotions`.

- [ ] **Step 2: Re-confirm the "two patches" question is moot for this project**

```bash
find . -iname "*.patch" -not -path "./third_party/*"
```

Expected: empty output. Record: unlike the prior `knockout-lab` project (which carried `0001-fix-genesis-phase-0-integration.patch` and `0002-add-knockout-fighter-factory.patch`), this project's Genesis-integration fixes are **runtime monkeypatches in `knockout/eval/harness.py`** (`_patch_genesis_contact_buf_return_type`, the `TerrainConfig.terrain_proportions` array wrapping, the cwd-fix context manager for MJCF asset resolution) — zero vendor edits, zero patch files to keep in sync with pin bumps. This is a *stronger* integration posture than the spec's Gate 2 originally anticipated, not a like-for-like "do the old patches still apply" question.

- [ ] **Step 3: Re-confirm the full eval suite passes on the real backend**

```bash
python -m pytest tests/eval -v
```

Expected: all tests pass (36, after Tasks 1-3 add one), including `test_harness.py`'s two Genesis-backend integration tests.

- [ ] **Step 4: Record the DOF-count/training-cost note**

No comparison rig exists in this project (clean restart — `knockout_fighter.xml` was never carried into `knockout-lab-v2`), so frame this as an absolute characteristic, not a delta: `soma23` has **66 actuated DOF** (22 joints × 3-hinge ball-joint approximation) plus a 6-DOF free root — confirmed live via `session.kinematic_info.num_dofs` in `test_harness.py`. This is a materially higher-dimensional control problem than a typical ~21-DOF locomotion rig; flag as a training-cost consideration for whenever this project reaches Stage 2/3 of the pre-run gate ladder, not something to resolve in this spike.

---

### Task 8: Gate 3 — data-fit/licensing write-up

Every technical question here is already resolved by `docs/superpowers/specs/2026-07-08-institutional-knowledge-audit.md` findings #5 and #6 and the BONES-SEED deep-dive doc; this task only re-confirms and transcribes, it does not re-derive.

**Files:** none

- [ ] **Step 1: Re-confirm the license eligibility gate is still framed correctly**

```bash
curl -s https://huggingface.co/datasets/bones-studio/seed | grep -o "agree to share your contact information" | head -1
```

Expected: prints the string (confirms the dataset is still gated the same way as when the audit was written).

- [ ] **Step 2: Transcribe the binary eligibility gate and the RL carve-out into the scratch note**

From audit finding #5: only an "Academic User" or a "Qualifying Startup" (**<$1,000,000 USD annual gross revenue**) may use BONES-SEED under the open license; everyone else needs a paid license from `licensing@bones.studio`. §6 of the license explicitly permits training RL control policies against the dataset regardless of tier. **Which tier this project qualifies under is an explicit open business decision — do not guess or default to one in the findings doc; state it as unresolved.**

- [ ] **Step 3: Transcribe the combat-coverage numbers**

From audit finding #6 and the BONES-SEED deep-dive: "Martial Arts" = 20/142,220 (0.014%) in the published category table; an independent hands-on keyword search of the shipped 61-clip mini `MotionLib` found 1/61 combat-name match (a walk/turn clip, not a strike), plus a distinct sub-category of weapon-handling idle/locomotion clips (sword/shield, spear, rifle) worth flagging as combat-*adjacent* posture data, not a substitute for strike/attack content.

---

### Task 9: Deliverables — findings doc, run-ledger entry, deliverable folder cleanup

**Files:**
- Create: `docs/superpowers/specs/2026-07-09-soma-stack-spike-findings.md`
- Modify: `docs/run-ledger.md`

- [ ] **Step 1: Assemble the final `runs/soma_replay_probe/` layout**

```bash
find runs/soma_replay_probe -type f | sort
```

Expected to see, at minimum: `shipped_mini/soma23_bones_seed_mini.pt`, `shipped_mini/clip_admission_*/result.json`, `shipped_mini/render/{front,side}.mp4`, `kimodo_self_converted/output.motion`, `kimodo_self_converted/clip_admission_*/result.json`, `kimodo_self_converted/render/{front,side}.mp4` (if the suite replayed far enough to render despite failing admission — check `admit_clips.py`: render only runs if the suite `passed`, so if Task 5 failed as expected, there will be **no** render dir for `kimodo_self_converted`; note this explicitly rather than treating it as a missing artifact), and (if Task 6 was completed) `bones_seed_self_converted/*.motion` + its own `clip_admission_*/result.json` + render.

- [ ] **Step 2: Write the findings doc**

```markdown
# SOMA-Stack Spike: Findings & GO/NO-GO

**Date:** <today's date>
**Spec:** `docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md`
**Plan:** `docs/superpowers/plans/2026-07-09-soma-stack-spike-execution-plan.md`

## Gate 0 — Rig ships
Already passed per the spec (§2) — `soma23_humanoid.xml` confirmed physics-ready, cloned at `third_party/ProtoMotions` pin `d85bc21`.

## Gate 1 — Genesis replay
- **1a (shipped mini clip):** <PASS/FAIL — paste the exact check-by-check result from Task 4 Step 8>. Backend asserted: Genesis (`GenesisEvalSession.setup()`'s own assertion). Artifacts: `runs/soma_replay_probe/shipped_mini/`.
- **1b (Kimodo NPZ, zero-download mechanical proof — NOT BONES-SEED-provenanced):** <paste Task 5's exact failing checks and evidence>. This confirms the converter->MotionLib->Genesis->suite pipeline is mechanically sound; the failure is a property of this one sample clip (or `left_right_sides_not_swapped`'s behavior on it), not the pipeline itself (the suite's own unit tests, Tasks 1-3, pass on synthetic fixtures) — flagged as an open, unresolved question, not fixed in this spike.
- **1c (raw BONES-SEED BVH clip):** <if Task 6 was completed: paste the exact result. If not: state plainly "Not executed — requires a human Hugging Face account to accept the BONES-SEED license (huggingface.co/datasets/bones-studio/seed); no substitute clip was used in its place.">

## Gate 2 — Integration cost
- Pin: `d85bc21`, cloned and `pip install -e`'d, confirmed live.
- Patches: the prior project's two patch files do not apply to this project — superseded by runtime monkeypatches in `knockout/eval/harness.py` (zero vendor edits either way).
- Full eval suite: <N> passed / 0 failed on the real Genesis backend (`python -m pytest tests/eval -v`).
- DOF: 66 actuated + 6 root — a materially higher-dimensional control problem than a typical ~21-DOF rig; no in-project prior rig to diff against (clean restart).

## Gate 3 — Data fit / licensing
- Eligibility: binary gate (Academic User or <$1M-revenue Qualifying Startup use the open license; else a paid license from Bones Studio) — **which tier this project qualifies under is an open business decision, not resolved by this spike.**
- RL training carve-out: license §6 explicitly permits training control policies against the dataset regardless of tier.
- Combat coverage: 20/142,220 (0.014%) "Martial Arts" category; 1/61 hands-on keyword match in the shipped mini clip (a walk/turn, not a strike); a distinct weapon-idle/locomotion sub-category exists as combat-adjacent posture data only.

## Verdict
<GO / NO-GO / PARTIAL, per the spec §12 rule, citing the specific gate results above that drove it. Do not default to GO if Gate 1c was not executed — say PARTIAL and name exactly what remains unresolved (the raw-BONES-SEED-provenance requirement and the business licensing-tier decision).>

## Open decisions for the user (not resolvable by this spike)
1. BONES-SEED licensing tier (Academic User / Qualifying Startup / paid license) — a business fact.
2. Whether Task 5's Kimodo-sample admission failure warrants further investigation before treating the eval suite as fully trustworthy on generated (non-BONES-SEED) content.
3. Whether to proceed with `soma23` adoption (retiring any future custom-rig plan) given the above.
```

Fill in every `<...>` placeholder with the actual data gathered in Tasks 4-8 before saving — an unfilled placeholder in this doc is a plan failure, not an acceptable final state.

- [ ] **Step 3: Append the run-ledger row, flagging the scope tension explicitly rather than silently picking a side**

`docs/run-ledger.md` currently scopes itself to "full training runs only," which this spike is not. Per `CLAUDE.md` rule 4, do not unilaterally decide whether this spike qualifies as an exception — add the row with an explicit caveat instead of guessing:

```markdown
---

**Note:** the SOMA-stack spike (below) is not a training run; recorded here as an explicit exception pending a decision on whether this ledger's scope note should be loosened for spikes. See the findings doc for the full evidence trail.

| Run | Change | Key result | Verdict |
|---|---|---|---|
| soma-stack-spike | Evaluate soma23 + BONES-SEED as a replacement motion-supply front end (spec: `2026-07-07-soma-stack-spike-design.md`) | <one-line summary of Gate 1/2/3 results> | <GO/NO-GO/PARTIAL — same as the findings doc> |

Decisions (soma-stack-spike):
- **Confirmed facts:** <e.g. "soma23 + shipped mini MotionLib replay cleanly on Genesis (Gate 1a); ProtoMotions pin d85bc21 integration cost is low (no vendor patches needed, harness monkeypatches only)">
- **Ruled out:** <e.g. "the NVIDIA SOMA Retargeter is not needed for a same-topology target, confirmed by the tool decision in the spec §8">
- **Next-step decision:** <one of: adopt soma23 and proceed to rebuild configs/robot + full eval-gate suite against it; hold pending the BONES-SEED licensing-tier decision; or NO-GO with the specific blocking evidence>
```

- [ ] **Step 4: Final full-suite check and commit**

```bash
python -m pytest tests/eval -v
git add docs/superpowers/specs/2026-07-09-soma-stack-spike-findings.md docs/run-ledger.md runs/soma_replay_probe
git status
```

Expected: `runs/soma_replay_probe` artifacts are **not** gitignored (only `runs/` with a `!runs/baseline/` exception is — confirm via `git check-ignore -v runs/soma_replay_probe/shipped_mini/result.json`; if it's ignored, that's a genuine tension with spec §7's deliverable requirement — surface it as a decision rather than force-adding a large binary artifact tree into git history, e.g. by instead linking the findings doc to the artifacts' absolute path and leaving them untracked).

```bash
git commit -m "docs: record SOMA-stack spike findings and run-ledger entry"
```

---

## Self-review checklist (already applied while writing this plan)

- **Spec coverage:** Gate 0 (moot, already passed) — not a task; Gate 1 (Tasks 1-6); Gate 2 (Task 7); Gate 3 (Task 8); Deliverables §7 (Task 9); Tool decision §8 (already decided, cited in Task 6's converter-script correction); Out-of-scope §9 (no training/ONNX/full-corpus/retargeter tasks present); GO/NO-GO rule §12 (Task 9's findings doc template).
- **Placeholder scan:** the only bracketed `<...>` placeholders are inside the findings-doc *template* in Task 9 Step 2, which Task 9 Step 2's own instruction explicitly requires filling with real gathered data before saving — this is a document-generation task, not a plan-completeness gap.
- **Type/name consistency:** `self_penetration_within_bound`, `body_bounding_radii`, `self_collision_exclusion_pairs`, `mjcf_path_from_robot_config` are named identically across Tasks 1-3 and match the existing suite's calling convention (`result.add(check_fn(...))`, `CheckResult(name=..., passed=..., backend=..., evidence=..., threshold=...)`).
