# Phase 1 Foundation + Mimic Stand Readiness — Architecture Review

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

**Date:** 2026-07-11  
**Reviewed design:** `docs/superpowers/specs/2026-07-11-phase1-foundation-and-stand-readiness-design.md`  
**Verdict:** Revise before implementation planning

## 1. Summary

The high-level delivery order is sound: motion supply and rig wiring precede observation validation and PPO. The selected Genesis timing (`fps=60`, `decimation=2`, `substeps=2`), plain PPO Mimic recipe, MuJoCo visual-oracle role, no-reward-retuning rule, and zero-vendor-edit constraint all match the repository and project contract.

The design is not yet implementation-ready because four boundaries can certify the wrong artifact:

1. correction provenance is not bound to motion-file contents;
2. runtime and on-disk correction can both run;
3. clip admission is not enforced by the training load path; and
4. physical clip admission is conflated with semantic stand/idle membership.

## 2. Approval blockers

### 2.1 The embedded correction sentinel is not reliable

**Design references:** lines 108–110, 122, 141–142, 154, 176.

The proposed `soma23_left_x_corrected: True` field is not reliably preserved by standard ProtoMotions MotionLib I/O:

- `RobotState.from_dict` ignores keys that are not dataclass fields, so a sentinel embedded in a `.motion` payload is discarded.
- `MotionLib.save_to_file` writes only `MotionLib._fields`, so repacking a corrected library strips arbitrary metadata.
- `MotionLib.load_from_file` can attach extra keys from a manually authored packed dictionary, but the standard save path does not emit them.

Evidence:

- `third_party/ProtoMotions/protomotions/simulator/base_simulator/simulator_state.py:245–262`
- `third_party/ProtoMotions/protomotions/components/motion_lib.py:499–528`
- `third_party/ProtoMotions/protomotions/components/motion_lib.py:666–711`

A boolean is also insufficient provenance even if manually retained. It does not prove which source bytes were transformed, which transform version ran, whether the file changed afterward, or whether the resulting bytes were the artifact that passed admission.

**Required change:** replace the boolean sentinel with a knockout-owned, content-bound provenance contract containing at least:

- source artifact digest;
- corrected artifact digest;
- correction algorithm/version;
- admission gate version; and
- recorded admission result for that exact corrected digest.

Training must verify that contract before constructing the environment.

### 2.2 Runtime and on-disk correction can double-apply

**Design references:** lines 110–113 and 141.

`GenesisEvalSession.setup()` currently installs `apply_soma23_left_x_sign_correction` unconditionally after MotionLib construction. The helper is idempotent only within one MotionLib instance through its in-memory `_soma23_left_x_corrected` attribute. That attribute does not identify motion data already corrected on disk.

Loading corrected data and then installing the runtime adapter would negate the affected DOFs a second time and restore the defect.

Evidence:

- `knockout/eval/soma23_motion.py:25–58`
- `knockout/eval/harness.py:184–230`

**Required change:** define exactly one correction owner and make the two modes mutually exclusive:

- legacy uncorrected artifact → runtime adapter; or
- corrected artifact → no runtime adapter.

Verification must include:

1. corrected data passing admission with the runtime adapter disabled;
2. legacy data passing through the adapter;
3. an explicit failure when corrected data is routed through the legacy path; and
4. unchanged output when the selected correction path is initialized twice.

### 2.3 Admission is not blocking on the training path

**Design references:** lines 19, 122, 146 and 175.

The repository has an admission suite and CLI, but no training preflight or shared MotionLib loader currently verifies that the file passed admission before `build_all_components`. The correction helper is likewise wired into the eval harness, not a training construction path.

The design therefore describes a target state as though it were an existing architectural guarantee.

**Required change:** add one shared knockout-owned MotionLib factory/preflight used by training and eval. Before environment construction, it must:

1. identify the exact motion artifact by digest;
2. establish which correction mode applies;
3. reject missing or mismatched correction provenance;
4. verify an admission PASS for the exact corrected digest and gate version; and
5. return the MotionLib through the same configuration path used by the experiment.

An eval-only CLI invocation is not sufficient enforcement.

### 2.4 Full-gate PASS does not mean “idle”

**Design references:** lines 21, 44 and 145.

Phase 6 establishes physical clip-admission results, not task semantics. Among the first ten clips, the six full-gate PASS motions are 0, 2, 3, 5, 6 and 8. Only motion 0 is clearly an idle clip; the remainder include walk, jump, gesture and jog content.

Evidence:

- `docs/superpowers/specs/2026-07-10-clip-admission-gate-results.md:284–309`

Using the full PASS set as the stand MotionLib would train a mixed locomotion/gesture objective while calling it stand readiness.

**Required change:** define two independent predicates:

- **physical admission:** the clip passes the versioned clip-admission suite;
- **stand membership:** the admitted clip independently satisfies explicit idle/stance semantics.

The stand set must be the intersection. Record both decisions per clip. Human visual review remains required, but should not be the only semantic definition.

## 3. High-priority architecture loopholes

### 3.1 The on-disk correction semantics are underspecified

**Design references:** lines 106–108 and 165.

The current runtime fix changes decoded left-`_x` `dof_pos`/`dof_vel` while preserving the body-space reference trajectory. The phrase “correct `lrs` and keep derived tensors consistent” does not define which representation is canonical or which tensors must remain invariant.

Blindly regenerating every derived field from modified `lrs` could alter the reference body trajectory that Mimic is supposed to track. Modifying only `lrs` creates a deliberate representational distinction that must be documented and tested.

**Required change:** specify invariant behavior before choosing the storage implementation:

- reference global body position/rotation trajectories remain unchanged;
- actuator-space left-`_x` positions and velocities use the MJCF convention;
- contact labels remain aligned frame-for-frame;
- unaffected DOFs remain unchanged; and
- correction is applied exactly once.

Only after these invariants pass should the design choose between an on-disk representation and a shared load-time adapter.

### 3.2 The experiment must not own its certifying gate thresholds

**Design references:** lines 74–82.

Placing Stage-1 probe thresholds in the training experiment lets the candidate configuration redefine the test that certifies it. This is a self-certification loophole.

**Required change:** gate definitions and thresholds belong in eval components or a versioned gate profile. The experiment may select a fixed profile, but must not define or mutate its pass criteria.

### 3.3 Editing the canonical experiment for diagnostics harms reproducibility

**Design reference:** line 89.

“Edit the experiment module” for one-off diagnostics makes the canonical baseline mutable and obscures attribution between runs.

**Required change:** use immutable, named override files. Copy each override and its digest into the run artifacts, then confirm all effective values in `resolved_configs.pt`.

### 3.4 “Exactly 150 learning iterations” is ambiguous

**Design references:** lines 23, 80, 126, 144 and 178.

ProtoMotions is limited by `training_max_steps` and calculates:

```text
max_epochs = training_max_steps // total_envs // num_steps
```

Evidence:

- `third_party/ProtoMotions/protomotions/agents/base_agent/agent.py:109–123`

A standalone value of 150 does not establish 150 PPO epochs.

**Required change:** define `SHORT_PROBE_EPOCHS = 150`, derive `training_max_steps` from resolved `num_envs`, `num_steps` and world size, and assert before launch that the resolved configuration produces exactly 150 epochs.

### 3.5 The “single config home” claim overstates ProtoMotions integration

**Design references:** lines 72–91.

`train_agent.py` still requires robot name, simulator, environment count, batch size, motion path, experiment path and experiment name. The experiment module can be the canonical baseline composition, but it cannot be the only runtime input without a knockout launcher that supplies the required interface.

Evidence:

- `third_party/ProtoMotions/protomotions/train_agent.py:150–196`

**Required change:** document:

- which values the experiment owns;
- which required CLI fields the thin launcher supplies;
- how override files are loaded;
- which values may vary per run; and
- the assertions performed against `resolved_configs.pt`.

The working path should also match the existing singular `configs/experiment/` directory, not `configs/experiments/`.

### 3.6 Robot configuration currently has a competing construction path

**Design references:** lines 18, 43, 60, 123 and 143.

Eval currently constructs `soma23` through `knockout/eval/harness.py::soma23_robot_config`, which also repairs ProtoMotions' cwd-dependent asset resolution. Adding a separate wrapper under `configs/robot/` without migrating this logic would create two robot-config homes.

Evidence:

- `knockout/eval/harness.py:90–132`

**Required change:** move the shared factory to `configs/robot/soma23.py`; training and eval must import it. The wrapper should preserve the cwd/absolute-asset-root repair and must not restate MJCF truth or `control_info`.

### 3.7 The short-probe diagnostics are incomplete

**Design references:** lines 126 and 168.

The design mentions tracking movement and explained variance, but omits required evidence for:

- deterministic versus stochastic evaluation;
- termination distribution;
- reward-component balance;
- action standard-deviation drift; and
- maximum per-dimension KL.

The exact existing keys include:

- `eval/gt_error/mean`
- `eval/gr_error/mean`
- `eval/max_joint_error/mean`
- `critic/explained_variance`

Evidence:

- `third_party/ProtoMotions/examples/experiments/mimic/mlp.py:154–185`
- `third_party/ProtoMotions/protomotions/agents/evaluators/base_evaluator.py:241–274`
- `third_party/ProtoMotions/protomotions/agents/ppo/agent.py:628–646`

`knockout/protomotions_ext/` is currently empty, so required PPO diagnostics must be verified or implemented before launch rather than assumed.

### 3.8 “Representative frames” permits visual false greens

**Design reference:** line 124.

A mirrored-limb defect can be transient or hidden during asymmetric gait. “Each clip (or representative frames)” allows the review to miss the frame where the defect is visible.

**Required change:** render the complete clip or a deterministic coverage set that includes:

- uniformly sampled frames;
- joint-angle extrema;
- symmetry-sensitive poses; and
- contact transitions.

Record the reviewed artifact and verdict.

## 4. Additional corrections

1. Rung 0 should require the Genesis-backed `load_fidelity_to_reference` check to report `backend == "genesis"`. The entire suite does not run in Genesis; corpus-only checks correctly report no simulator backend.
2. Obs-faithfulness currently constructs its robot config through the eval harness, not the experiment module. It must consume the new shared robot factory or the resolved experiment configuration.
3. Stage-1 probes are greenfield in this repository. The work package must explicitly build them before rung 3 rather than imply the suite already exists.
4. The plain Mimic configuration must include `configure_robot_and_simulator`, which enables the foot contact bodies required by the reference recipe.
5. Batch admission and stand-library construction need an explicit tool or workflow. The current admission CLI processes one motion index at a time.
6. The Phase 1 work must explicitly supersede the guardrail-hardening plan's temporary decision to retain the runtime correction for legacy eval data.

## 5. Verified design claims

The following statements are supported and should remain:

- `soma23` Genesis simulation parameters are `fps=60`, `decimation=2`, `substeps=2` (`third_party/ProtoMotions/protomotions/robot_configs/soma23.py:96–121`).
- `examples/experiments/mimic/mlp.py` is a plain PPO Mimic recipe, not AMP/ASE.
- MuJoCo is used only as the visual/FK oracle; physics and observation gates remain on Genesis.
- No reward coefficient retuning or bespoke shaping is introduced.
- No edit under `third_party/ProtoMotions/` is required.
- `resolved_configs.pt` remains the effective runtime truth.

## 6. Minimum revision before approval

1. Replace the embedded boolean sentinel with versioned, digest-bound provenance.
2. Specify one correction owner and prohibit runtime plus on-disk double application.
3. Add a shared training/eval MotionLib factory that enforces correction and admission before environment construction.
4. Define stand membership separately from physical clip admission.
5. Move gate thresholds out of the experiment module.
6. Replace canonical-config editing with immutable, run-recorded overrides.
7. Define 150 as PPO epochs through resolved `training_max_steps`.
8. Add the required short-probe diagnostics and deterministic-eval evidence.
9. Make complete or deterministic coverage rendering the visual gate.

Once these changes are incorporated, the design's layered supply → robot → gates → experiment → short-probe sequence is suitable for implementation planning.
