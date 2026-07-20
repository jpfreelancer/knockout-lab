# Eval Gates: Clip-Admission + Obs-Faithfulness — Design

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

**Date:** 2026-07-08
**Status:** Design (approved in brainstorming; pending user spec review → writing-plans)
**Scope owner:** eval-gate library rebuild against `soma23`
**Source catalog:** `docs/eval-gates-catalog.md`

---

## 1. Purpose & scope

Rebuild the first slice of the permanent eval-gate library (`knockout/eval/`) against the SOMA
stack (`soma23` rig + BONES-SEED corpus, ProtoMotions + Genesis backend). This slice covers only
the gates that unblock the **current active work** — the SOMA-stack spike (Genesis kinematic
replay) and Phase 0-1 — plus the shared foundation every later gate will reuse.

**In scope (this design):**

- A **shared Genesis harness** (`GenesisEvalSession`) — the single backend-touching module.
- A **clip-admission suite** — built as an *extensible admission pipeline* with a source-topology
  switch, since future clip-generation work is the primary consumer.
- An **obs-faithfulness suite** — the highest-leverage bug-class prevention (quaternion, DOF order).
- A **render** path (front+side visual gate) via the MuJoCo visual oracle.

**Explicitly out of this slice** (each becomes its own design when its trigger arrives):

- **Tier 2** — equilibrium-honesty, zero-action hold, bounded-random-action, torque saturation,
  contact-force noise floor → when Phase 2 ("stand") training approaches.
- **Tier 4** — ONNX/inference parity, contact-match reward guard, stabilizability (LQR + empirical
  hold) → when their dependency (an exported policy, a contact-match reward, a mysterious stand
  failure) actually exists.

### 1.1 Gate audit (why this slice, and what the new stack changes)

The catalog was inherited from the prior stack (Mixamo → Blender → hand-authored custom rig,
cross-skeleton retargeting). Several gates existed to catch failure classes the SOMA stack **removes
by construction**. Criticality tiers and stack-driven relaxations:

| Gate | Tier | New-stack effect |
|---|---|---|
| Shared Genesis harness | 1 (prereq) | New — everything sits on it |
| Clip validity (#9) | 1 (spike Gate 1) | **Relaxes**: reflection/handedness/limb-inversion removed for SOMA-topology sources (subselect, not retarget). Residual coordinate-convert + subselect + Genesis-load checks remain. Full-strength on first Genesis verification. |
| Obs faithfulness (#10) | 1 | **Does not relax — more important** (66 DOF, 3-hinge joints; quaternion split unchanged) |
| Default-pose render (#7) | 1 | Unchanged (spike deliverable); render backend forced to MuJoCo oracle on this WSL2 |
| Equilibrium honesty (#6) | 2 | Unchanged — deferred |
| Contact-force noise floor (#5) | 2 | Rig-new (soma23 contype asymmetry) — deferred |
| Zero-action / random / torque (#1,2,4) | 2 | Unchanged — deferred |
| Foot collision geometry (#8) | 3 | Cheap — folded into per-frame pose checks |
| Sole-flatness, pose-sanity, reachability | 3 | **Demoted** to on-demand / per-frame clip checks (they existed to validate hand-authored nominal poses; imitation supplies the pose) |
| Config-wired (#11) | 3 | Trivial — deferred to training-config work |
| Joint-limit clamp (#3) | 3 | **Near-inert** on soma23 (uniform ±180°); anatomical guard must live in clip/pose validity instead |
| ONNX parity | 4 | No policy yet — deferred |
| Contact-match reward guard | 4 | No contact-match reward yet (Phase 4) — deferred |
| Stabilizability (LQR + empirical) | 4 | Heaviest; may never be needed under pure imitation — deferred |

**The relaxation is safe only after one real verification.** SOMA topology-match is proven under
ProtoMotions' backends *generally*, not Genesis specifically. So the corruption checks default **ON**
and are skippable only for a `soma_subselect` source already verified once through the real Genesis
pipeline (that verification is the spike's job). Relaxing before that first Genesis run is a
textbook false-green.

---

## 2. Non-negotiables carried in

From `CLAUDE.md`, `.cursor/rules/`, and the catalog:

- **Gates run on the real backend (Genesis) and assert it.** A gate on fake physics certifies
  against fake physics. Every physics/replay `CheckResult` records `backend == "genesis"`.
- **Gates eliminate obvious failure; they never predict success.** Green = "no obvious failure
  found." A clean admission never means "trainable."
- **Name by function.** No gate id / phase number in any module, file, CLI, or dir name. Gate
  identity is data in `runs/eval/<id>/`, never a name.
- **Single source of truth — import, never redefine.** Joint count/order/limits/geometry come from
  the MJCF via `extract_kinematic_info`; PD gains from `control_info`; runtime hyperparams from the
  resolved config. No local restatement.
- **Quaternion converted exactly once.** Raw Genesis entity is `wxyz`; ProtoMotions common API
  (`get_root_state().root_rot`, `RobotState.rigid_body_rot`) is `xyzw` after `data_conversion`.
  MotionLib returns COMMON/`xyzw`. Prefer projected gravity for uprightness.
- **Bind state by name at every engine boundary**, never by position.

---

## 3. Grounded API surface (from the vendored checkout)

Verified in `third_party/ProtoMotions/` (pin `d85bc21`):

- **Genesis-faithful replay path:** `examples/env_kinematic_playback.py --simulator genesis` →
  `KinematicReplayControl` (`protomotions/envs/control/kinematic_replay_control.py`) drives
  `motion_lib.get_motion_state(...)` → `ResetState.from_robot_state(...)` →
  `simulator.reset_envs(...)`. The lower-level `motion_libs_visualizer.py` **does not support
  Genesis**.
- **`KinematicReplayControl` resets each step and zeros velocities → bypasses the physics solver.**
  Sim contact forces are ~0 during pure kinematic replay. Foot-slide/penetration are **geometric
  checks on replayed reference kinematics** (`get_bodies_state` positions); reference contacts come
  from the clip's own `rigid_body_contacts`, not sim forces.
- **MotionLib** (`protomotions/components/motion_lib.py`): `get_motion_state(motion_ids,
  motion_times)` (interpolated) / `get_motion_state_exact_frame(...)` (no blend) → `RobotState`
  (COMMON, `xyzw`) with `rigid_body_pos`, `rigid_body_rot`, `dof_pos`, `dof_vel`,
  `rigid_body_vel/ang_vel`, `rigid_body_contacts`.
- **KinematicInfo** (`protomotions/components/pose_lib.py`): `extract_kinematic_info(mjcf_path)` →
  `body_names`, `dof_names`, `dof_limits_lower/upper`, `hinge_axes_map`, `parent_indices`,
  `num_bodies`, `num_dofs`. Name→index is `list.index(...)`. Wired in `RobotConfig.__post_init__`.
- **Genesis state I/O** (`protomotions/simulator/genesis/simulator.py`,
  `protomotions/simulator/base_simulator/simulator.py`): `get_root_state`, `get_bodies_state`,
  `get_robot_state`, `get_bodies_contact_buf`, `get_binary_body_contacts`; set via `reset_envs`
  (COMMON in → sim conversion inside). `GenesisSimulatorConfig.w_last=False` documents the wxyz
  entity convention.
- **Render:** Genesis frame capture always goes through offscreen `add_camera` →
  `_perspective_view.render()` — the OSMesa/pyrender path that **fails on this WSL2**. The
  interactive viewer is never captured from, and Genesis's L-key recorder is unimplemented
  (`_init_keyboard()` is a `pass`). MuJoCo's `_write_viewport_to_file` uses `mujoco.Renderer`
  headlessly — the only evidenced-working path. ProtoMotions ships **no** front+side preset (single
  trailing follow-cam only).
- **Verify-first gotcha:** Genesis `_get_simulator_bodies_contact_buf` returns a raw `Tensor` while
  `get_bodies_contact_buf` expects `.convert_to_common()` — a possible upstream bug to verify before
  any contact-force gate trusts the readback.

---

## 4. Architecture (Approach 1: composable check registry + thin suites)

### 4.1 Package layout (name-by-function)

```
knockout/eval/
  harness.py          # GenesisEvalSession — shared backend fixture
  result.py           # CheckResult / SuiteResult + runs/eval writer
  render.py           # front+side render via MuJoCo visual oracle
  checks/
    clip_kinematics.py    # foot-slide, self-penetration, bone-length, load-fidelity
    clip_poses.py         # per-frame: support-polygon, sole-flatness, joint-range sanity
    clip_topology.py      # reflection / handedness / limb-inversion (non-SOMA / unverified sources)
    obs_faithfulness.py   # projected-gravity, dof-channel order, post-reset contact, quaternion-once, contact-buffer wiring
  suites/
    clip_admission.py     # composes replay + kinematics + poses + (topology?) + render
    obs_faithfulness.py
tools/eval/
  admit_clips.py      # thin CLI → clip_admission suite
  check_obs.py        # thin CLI → obs_faithfulness suite
tests/eval/
  test_clip_admission.py
  test_obs_faithfulness.py
```

### 4.2 `GenesisEvalSession` (harness)

The single backend-touching module. Constructor initializes only `self`; expensive work in
`setup()` (clean-code: no side-effects in constructors).

- `setup()` builds the Genesis sim through ProtoMotions' own config path — `robot_config("soma23")`
  + `simulator_config("genesis", ...)` — so rig, DOF order, PD gains, and sim params come from the
  resolved config, never restated here.
- Extracts `KinematicInfo` via `extract_kinematic_info(mjcf_path)`; builds name→index maps once
  (`dof_names.index`, `body_names.index`). Every check binds by name.
- **Asserts backend is Genesis** and stamps it into every `CheckResult`.
- Exposes thin accessors (`bodies_state()`, `root_state()`, `binary_contacts()`) and a **replay
  driver** running `KinematicReplayControl` over a supplied `MotionLib` (the only Genesis-faithful
  replay path).

### 4.3 Result schema & run-folder layout

```python
@dataclass
class CheckResult:
    name: str                # function name, e.g. "foot_slide_within_bound"
    passed: bool
    backend: str             # "genesis" for replay/physics checks — asserted, recorded
    evidence: dict           # metric values that justify the verdict
    threshold: dict          # bounds applied (a green is auditable)
```

- `SuiteResult` aggregates `CheckResult`s; overall pass = **all** passed (a suite is a conjunction).
- Each run writes `runs/eval/<suite-function-name>_<timestamp>/`: `result.json`, a pointer to the
  `MotionLib .pt` used, and render frames/mp4. Named by function; gate identity is data in the
  folder.
- `evidence` + `threshold` are both recorded so a green shows *what value passed what bound*, not
  just a boolean.
- The harness is the **only** backend-touching module; checks are pure fns over state tensors —
  unit-testable with fixtures, and the same check code runs under replay and (later) under a
  physics-stepped probe unchanged.

---

## 5. `suites/clip_admission.py` — extensible admission suite

Inputs: a `MotionLib .pt`; a declared `source_topology` ∈ {`soma_subselect`, `non_soma_retargeted`}.
Runs cheap→expensive, short-circuits on hard fail, writes one `runs/eval/clip_admission_<ts>/`.

1. **Load + finiteness** — no NaN/Inf in any `MotionLib` field. Cheapest kill.
2. **Genesis kinematic replay** — harness replay driver, reading back per-frame `bodies_state`.
   Backend asserted = Genesis.
3. **Kinematic checks (`clip_kinematics.py`)** — pure fns over replayed body positions:
   - **bone-length invariance** — parent→child body distance constant across frames (via
     `KinematicInfo.parent_indices`).
   - **self-penetration** — min pairwise distance between non-adjacent collision bodies above bound;
     skip MJCF `<contact><exclude>` pairs.
   - **foot-slide** — horizontal foot displacement while that foot is in reference contact
     (labels from clip `rigid_body_contacts`) below a per-frame bound.
   - **load fidelity** — Genesis read-back pose ≈ commanded `MotionLib` reference (tol).
4. **Per-frame pose validity (`clip_poses.py`)** — matters more here (no ±180° backstop):
   - **support-polygon / reachability** — only on clip-labeled planted / low-root-velocity frames;
     **phantom-footprint pitfall guarded** (polygon from foot corners *at ground height* only, never
     the full XY projection).
   - **sole-flatness** — stance-frame contact-foot corners at ground height + sole normal ≈ vertical.
   - **joint-range sanity** — `dof_pos` within a knockout-owned **anatomical band** (not the rig's
     ±180°); the physics won't stop an impossible generated-clip frame.
5. **Source-topology corruption checks (`clip_topology.py`)** — reflection / handedness /
   limb-inversion. **Default ON.** Skippable *only* for a `soma_subselect` source already verified
   once through the real Genesis pipeline; always required for `non_soma_retargeted`.
6. **Render + round-trip** — MuJoCo-oracle front+side (§7) plus the name-keyed round-trip check.

**Verdict honesty (in `SuiteResult`):** carries `admits_kinematically: bool` and
`dynamic_trackability: "unverified"`. Kinematic replay proves the clip *sits on the rig*; it does
**not** prove a policy can *track* it (the "clip unreachable" imitation failure — tracking error
floors high — only shows in a training probe). A green never reads as "trainable."

---

## 6. `suites/obs_faithfulness.py` — four checks + one wiring guard

All on Genesis, each **wiring-not-values** (an off-distribution early policy must not trip them),
each using a *large* perturbation (a near-identity result proves nothing):

- **projected-gravity under forced tilt** — impose a large known tilt; assert the horizontal
  projected-gravity component grows as expected.
- **dof-channel order** — set each DOF to a unique known angle; assert obs joint-pos channel `i`
  maps to `dof_names[i]` (name-keyed). Catches a Genesis-order leak into the policy layout.
- **post-reset contact non-zero** — reset feet-on-ground, **step physics once**, assert foot contact
  ≠ 0. Catches the auto-reset false-all-clear (`set_qpos` without the solver leaves the buffer
  empty).
- **quaternion converted once** — impose a 90° yaw; assert common-API `root_rot` reads correct as
  `xyzw` while the raw entity is `wxyz` — one conversion at the boundary.
- **contact-buffer wiring guard** — verify the Genesis contact readback returns COMMON-ordered data
  (`.convert_to_common()`) **before** any contact-dependent gate trusts it. If the flagged upstream
  bug is real, it surfaces here as a documented failure, not a silent downstream corruption.

---

## 7. `render.py` — front+side visual gate (MuJoCo oracle)

- Driven by the **Genesis-replayed kinematic state** (read `root_state` + `dof` / `bodies_state`
  from Genesis in COMMON/`xyzw`), transferred **by joint/body name** into the **same `soma23`
  MJCF** loaded as a MuJoCo FK/visual oracle — never a second rig, never the physics backend.
- **Second-engine boundary → name-keyed round-trip check** (set a known pose in Genesis, transfer by
  name to MuJoCo, assert per-joint + per-quaternion agreement ≈ 0) *before* trusting any frame.
  Otherwise a DOF mis-order or wxyz/xyzw slip makes the render an instrument artifact. This
  round-trip is itself an emitted check.
- **Front + side = two explicit MuJoCo camera poses** in gate code (ProtoMotions ships none); frames
  → mp4 via moviepy (in `requirements/genesis.txt`).
- The render is the **visual gate only**; the validity verdict stays on Genesis. The oracle is
  verified against Genesis by round-trip so it can't silently lie.

---

## 8. Testing — validate-the-validator (`tests/eval/`)

Per `training-execution-protocols` §1: **write the corrupt-input test first (must fail loud), then
the valid case passes.**

- **Corrupt fixtures, one per check** — stretched-limb (bone-length), mirrored (topology),
  NaN-injected (finiteness), tilted-sole (sole-flatness), out-of-band joint frame (joint-range),
  DOF-permuted obs (channel order), identity-quat-under-tilt (projected-gravity). Each asserts the
  check **fails**.
- **Pure checks test without a sim** — corrupt/valid unit tests on fixtures; fast, no Genesis,
  CI-able via `python -m pytest tests/eval`.
- **One backend integration smoke** — the `GenesisEvalSession` builds and **asserts backend ==
  Genesis**. The only test needing the real sim; kept out of the fast unit path.

---

## 9. Gate-ladder wiring

- Clip-admission = pre-run ladder **probe #9** (and the SOMA-stack spike's **Gate 1**);
  obs-faithfulness = **probe #10**; render = the **probe #7** companion. **Stage-0/1** — cheap,
  pre-launch, not the training hot loop.
- `tools/eval/` CLIs are what a human/CI runs before a launch. **A failed check hard-crashes**
  (short-lived eval tool; warn-once is only for the training hot loop). Fail = hard block, no launch.
- Each run writes `runs/eval/<suite>_<ts>/` and gets one ledger row afterward (Run | Change | Key
  result | Verdict).

---

## 10. Rationale, relaxations, caveats (recorded)

- **Stack-driven relaxations** (§1.1): corruption checks removed-by-construction for `soma_subselect`
  (safe-default ON until first Genesis verification); signed knee/elbow-axis N/A (vendored 3-hinge
  rig); reachability/stabilizability/sole-flatness demoted to on-demand/per-frame; joint-limit clamp
  near-inert (±180°).
- **Caveats that keep greens honest:** kinematic ≠ dynamic (admits, never predicts trainable);
  relax-only-after-verification; render is the visual gate only (validity stays on Genesis); the
  Genesis contact-buffer `.convert_to_common()` gotcha is verify-first, not assumed.
- **One new owned constant:** the **anatomical joint-range band** (joint-range-sanity) is a value the
  MJCF deliberately omits (uniform ±180°). It is a **knockout-owned config** with one home
  (a documented constant in `configs/robot/` or an eval constants module) — *adding* a constraint the
  rig lacks, not restating the MJCF. Flagged so it is not mistaken for a single-source-of-truth
  violation.

---

## 11. Open items for the plan

- Exact numeric bounds (foot-slide tol, penetration min-distance, pose-error / load-fidelity tol,
  anatomical joint-range band per joint) — derived against `soma23`'s length scale during
  implementation, single-variable and documented.
- Whether the "already-verified source" state is tracked in the run-ledger vs a small manifest the
  CLI reads (affects when corruption checks may be skipped).
- Confirm/repro the Genesis contact-buffer `.convert_to_common()` gotcha empirically before relying
  on `get_bodies_contact_buf`.
