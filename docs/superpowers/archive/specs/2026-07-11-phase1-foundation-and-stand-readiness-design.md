# Phase 1 Foundation + Mimic Stand Readiness — Design

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

**Date:** 2026-07-11  
**Status:** Design (revised post-review)  
**Owner:** ML / training  
**Parent:** `docs/superpowers/specs/2026-07-09-soma-stack-training-pipeline-design.md` (§4 Stage A, §5 Stage B remainder, §6 Stage C stand *readiness only*)  
**Prior evidence:** `docs/superpowers/specs/2026-07-10-clip-admission-gate-results.md` (Phases 4–6); `docs/superpowers/specs/2026-07-10-soma23-left-side-dof-sign-bug-findings.md`  
**Review:** `docs/superpowers/specs/2026-07-11-phase1-foundation-and-stand-readiness-review.md`

---

## 1. Purpose & scope

**Goal:** Close PRD Phase 1 (Stage A rig port + clip ingestion; Stage B remaining validation) and bring Mimic **stand** to launch-ready on Genesis — short-probe runnable, not a finished stand policy.

**In scope**

- Left-`_x` supply correction on disk with digest-bound provenance + fail-closed training preflight (choice **C** from design brainstorm)
- Exactly one correction owner per artifact: legacy uncorrected → runtime adapter; corrected on disk → no runtime adapter
- Shared knockout-owned MotionLib factory/preflight used by **training and eval** — admission and provenance enforced before environment construction
- Thin `configs/robot/soma23.py` wrapper over ProtoMotions `soma23` (choice **A**); training and eval import the same factory (migrated from eval harness)
- Promote clip-admission from advisory → **blocking** on any training MotionLib load path
- Two independent clip predicates: **physical admission** (versioned clip-admission suite PASS) and **stand membership** (explicit idle/stance semantics); stand set = intersection
- Phase 1 exits: obs-faithfulness on Genesis; visual oracle (MuJoCo render) on the stand clip set
- Stand MotionLib from shipped-mini clips that pass **both** predicates; Uniform convert→correct→admit path proven on ≥1 clip (hybrid **C** — Uniform not on stand critical path)
- Plain Mimic experiment (`examples/experiments/mimic/mlp.py` recipe; choice **A**) with Genesis `fps=60`, `decimation=2`, `substeps=2`; includes `configure_robot_and_simulator` for foot contact bodies
- Stage-1 probe suite (greenfield — must be built) + gate ladder through **short probe launchable at exactly `SHORT_PROBE_EPOCHS = 150` PPO epochs**
- Batch admission + stand-library construction workflow (current CLI is one motion index at a time)
- Explicitly supersedes the guardrail-hardening plan's temporary decision to retain runtime correction for legacy eval data

**Out of scope**

- Walk / ASE / MaskedMimic / combat-clip curation (pipeline §4.1)
- BeyondMimic (`mlp_bm_l2c2.py`) — documented plateau pivot only; not bootstrap
- Reward coefficient or shaping changes
- Any edit under `third_party/ProtoMotions/`
- Completing a full stand training campaign or claiming a deployable / Phase-2-exit policy

**Approach:** Layered foundation → stand launch (brainstorm approach **1**). Admission and wiring before PPO; Uniform breadth does not block the first stand short probe.

---

## 2. Locked decisions

| Decision | Choice | Rationale |
|---|---|---|
| Scope | Phase 1 + stand readiness (A+B) | Foundation complete and first Mimic stand launchable |
| Left-`_x` | On-disk correction + digest-bound provenance + fail-closed preflight | Disk is source of truth; training never silently runs uncorrected or double-corrected motion |
| Correction owner | Mutually exclusive: legacy → runtime adapter; corrected artifact → no adapter | Runtime patch negates `dof_pos`/`dof_vel`; on-disk fix corrects `lrs` — both paths together restore the defect |
| Admission enforcement | Shared MotionLib factory on training + eval paths | Eval-only CLI is not sufficient; preflight before `build_all_components` |
| Stand clips | Physical admission ∩ stand membership; Uniform path smoke in parallel | Full-gate PASS includes walk/jog/jump — not equivalent to idle/stance |
| Robot port | `configs/robot/soma23.py` → PM `soma23` factory | MJCF remains sole rig truth; single home for cwd/asset-root repair |
| Mimic recipe | Plain `mlp.py` | Fewer moving parts; BeyondMimic reserved for plateau |
| Gate thresholds | Versioned gate profile — not owned by experiment module | Experiment may select a profile; must not define or mutate pass criteria |
| Short probe length | `SHORT_PROBE_EPOCHS = 150` via derived `training_max_steps` | ProtoMotions limits by `training_max_steps`, not a standalone iteration count |
| Delivery order | Layered (supply → robot → gates → experiment → ladder) | Matches physics→rig→obs→train discipline |

---

## 3. Architecture & data flow

```mermaid
flowchart LR
  BVH["Uniform BVH / shipped mini"] --> CONV["convert_soma23_*\n(pristine, vendored)"]
  CONV --> FIX["knockout post-convert rewriter\nleft-_x on lrs path\n→ corrected .motion/.pt"]
  FIX --> PROV["provenance sidecar\nsource/corrected digests\nalgo + gate version"]
  PROV --> ADMIT{"clip-admission\nBLOCKING"}
  ADMIT -->|fail| DROP["drop / fix clip"]
  ADMIT -->|pass| SEM{"stand membership\nidle/stance predicate"}
  SEM -->|fail| HOLD["admitted but not stand"]
  SEM -->|pass| LIB["stand MotionLib"]

  MJCF["vendored soma23 MJCF"] --> ROBOT["configs/robot/soma23.py\nshared factory"]
  ROBOT --> EXP["configs/experiment/\nmimic_stand.py\ncomposition home"]
  LIB --> FACTORY["shared MotionLib factory\npreflight + provenance"]
  FACTORY --> EXP
  EXP --> OF{"obs-faithfulness"}
  EXP --> ENV["Mimic stand env\n(Genesis)"]
  OF -->|pass| LADDER
  VIS["visual oracle\nfull clip / coverage set"] -.->|gate stand set| LIB
  FACTORY --> ENV
  ENV --> LADDER["rungs 0→4"]
```

### 3.1 Training-config composition home

All **composable** training configuration lives in **one** knockout experiment module (path fixed at plan time; working name `configs/experiment/mimic_stand.py`). That module is the canonical place that **composes**:

- robot (import from `configs/robot/soma23.py`)
- simulator (Genesis: `fps=60`, `decimation=2`, `substeps=2`)
- motion lib path (stand `MotionLib` only — loaded through the shared factory)
- env / agent / mimic recipe constants (verbatim from ProtoMotions `mlp.py` — composed once here, never re-tuned)
- `configure_robot_and_simulator` (foot contact bodies required by `contact_match_rew`)
- `SHORT_PROBE_EPOCHS = 150` (named constant; not a magic number at call sites)
- derived `training_max_steps` from resolved `num_envs`, `num_steps`, and world size
- gate profile **selection** (fixed profile id — thresholds live in the profile, not here)

**Thin launcher contract.** `train_agent.py` still requires runtime inputs the experiment module does not supply alone:

| Input | Owner |
|---|---|
| robot name, simulator backend | thin launcher (or experiment re-export) |
| `num_envs`, `batch_size` | launcher — may vary per run |
| motion path | launcher — must resolve to stand `MotionLib` with valid provenance |
| experiment path + experiment name | launcher |
| override file path (optional) | launcher — immutable named file, copied to run artifacts |

Before launch, assert `max_epochs == SHORT_PROBE_EPOCHS` from resolved `training_max_steps`, `num_envs`, `num_steps`, and world size:

```text
max_epochs = training_max_steps // total_envs // num_steps
```

CLI launchers, gate-ladder scripts, and probes **import from the experiment module** (or load `resolved_configs.pt` after resolve). They do **not**:

- accept a trail of hyperparam kwargs
- re-declare `action_scale` / batch / fps / epoch counts
- thread config fragments through helper signatures
- define or mutate gate pass thresholds

**Diagnostics and overrides:** use immutable, named override files the launcher loads. Copy each override and its digest into run artifacts; confirm all effective values in `resolved_configs.pt`. Never edit the canonical experiment module for one-off runs.

After first resolve, **`resolved_configs.pt` is the runtime truth** (resume ignores CLI `--overrides` — every changed knob must be confirmed present there).

### 3.2 Clean code (non-negotiable)

All new code follows `.claude/rules/clean-code.md` / `.cursor/rules/clean-code.mdc`:

- Names by function (no phase/gate ids in paths or symbols)
- Import, never redefine — single home per constant
- Functions ≤ ~30 lines body; ≤4 arguments (else one dataclass owned by the experiment module or a dedicated config type)
- No boolean flag arguments; no magic numbers outside MJCF / `control_info` / experiment module
- No vendored edits; hard assert at boundaries with offending values in the message
- No `print()` in library code

### 3.3 Left-`_x` correction (on-disk source of truth)

**Bug:** converter subselects SOMA → soma23 without sagittal reflection for mirrored left `_x` hinges; `get_motion_state` decodes `local_rigid_body_rot` (`lrs`) via `quat_to_exp_map`, so **`lrs` is the driving field** — fixing only `dps`/`dvs` is a no-op.

**Invariants (must hold before choosing storage implementation):**

1. Reference global body position/rotation trajectories remain unchanged.
2. Actuator-space left-`_x` positions and velocities use the MJCF convention.
3. Contact labels remain aligned frame-for-frame.
4. Unaffected DOFs remain unchanged.
5. Correction is applied exactly once.

**Fix location:** knockout post-convert rewriter (or convert wrapper: pristine converter → rewrite). Corrects `lrs` while preserving the invariants above. Does **not** embed metadata in the `.motion` payload — `RobotState.from_dict` discards non-dataclass keys and `MotionLib.save_to_file` writes only `_fields`.

**Provenance contract (knockout-owned sidecar per corrected artifact):**

- source artifact digest
- corrected artifact digest
- correction algorithm/version
- admission gate version
- recorded admission result (PASS/FAIL) for that exact corrected digest

Training and eval preflight verify this contract before constructing the environment.

**Correction owners (mutually exclusive):**

| Artifact state | Correction path |
|---|---|
| Legacy uncorrected (no provenance / pre-rewrite digest) | Runtime `apply_soma23_left_x_sign_correction` on load |
| Corrected on disk (valid provenance + PASS for corrected digest) | No runtime adapter |

**Verification (all required):**

1. Corrected data passes admission with the runtime adapter **disabled**.
2. Legacy data passes through the runtime adapter.
3. Corrected data routed through the legacy runtime path **fails** preflight.
4. Initializing the selected correction path twice produces unchanged output (idempotency).

**Visual:** symmetric-pose render no longer shows bird-leg on corrected clips.

### 3.4 Shared MotionLib factory / preflight

One knockout-owned factory used by training and eval. Before environment construction it must:

1. Identify the exact motion artifact by digest.
2. Establish which correction mode applies (§3.3 table).
3. Reject missing or mismatched correction provenance.
4. Verify an admission PASS for the exact corrected digest and gate version.
5. Return the `MotionLib` through the same configuration path used by the experiment.

Eval-only CLI invocation of clip admission is **not** sufficient enforcement.

### 3.5 Stand membership vs physical admission

Two independent predicates — record both per clip:

| Predicate | Definition |
|---|---|
| **Physical admission** | Clip passes the versioned clip-admission suite on Genesis (`backend=="genesis"` for simulator-backed checks) |
| **Stand membership** | Admitted clip independently satisfies explicit idle/stance semantics (not inferred from physical PASS alone) |

**Stand set** = physical admission ∩ stand membership.

Evidence: among the first ten shipped-mini clips, six pass full-gate admission (motions 0, 2, 3, 5, 6, 8) but only motion 0 is clearly idle; the remainder include walk, jump, gesture, and jog content (`docs/superpowers/specs/2026-07-10-clip-admission-gate-results.md`).

Human visual review remains required but is not the only semantic definition — stand membership criteria must be explicit and recorded per clip.

### 3.6 Gate profiles

Stage-1 probe thresholds and pass criteria live in eval components or a versioned gate profile. The experiment module may select a fixed profile id; it must not define or mutate thresholds. This prevents the candidate training configuration from redefining the test that certifies it.

---

## 4. Gate ladder — success criteria and hard stops

Cheap → expensive. Fail = hard stop, record verdict, do not proceed to the next rung. Green eliminates obvious failure; it does not predict a trainable or deployable policy.

| Rung | What runs | Success (all must hold) | Hard stop if |
|---|---|---|---|
| **0 — Clip admission (blocking)** | Shared factory preflight + `clip_admission` on Genesis for every clip in the stand `MotionLib` | Suite overall PASS; `load_fidelity_to_reference` reports `backend=="genesis"`; digest-bound provenance valid; correction owner matches artifact state | Any check FAIL; missing contacts; provenance mismatch; uncorrected artifact without legacy path; corrected artifact with runtime adapter; backend ≠ genesis |
| **1 — Obs-faithfulness** | `obs_faithfulness` on Genesis with robot config from `configs/robot/soma23.py` (same factory as experiment) | Quaternion converted once; DOF order; projected-gravity tilt; post-reset contact — all PASS | Any wiring check FAIL |
| **2 — Visual oracle** | MuJoCo front+side render of each stand clip — **full clip** or deterministic coverage set (uniformly sampled frames, joint-angle extrema, symmetry-sensitive poses, contact transitions) | Human eyeball: upright; no mirrored-limb / bird-leg tell; feet plant plausibly; reviewed artifact + verdict recorded | Visual reject of a clip still in the stand set |
| **3 — Stage-1 probe suite** | Zero-action lean (≥200 steps), bounded random NaN/Inf, joint-clamp, torque saturation, contact noise floor, default-pose render, foot geometry, config-wired — **built greenfield**; thresholds from gate profile | Each probe's pass signal from `training-execution-protocols` §1; gate on **lean** (horizontal projected gravity) over the window, not CoM at t=0 alone; changed knobs present in `resolved_configs.pt` | Any probe FAIL; dynamics knob missing from `resolved_configs.pt`; probe suite not yet built |
| **4 — Short probe** | Plain Mimic stand on Genesis for **exactly `SHORT_PROBE_EPOCHS = 150` PPO epochs** (asserted from `resolved_configs.pt`) | Completes 150 epochs without NaN/Inf; primary tracking metric moves off topple-baseline; `critic/explained_variance` not collapsed; deterministic eval tracked separately from stochastic; termination distribution recorded; reward-component balance recorded; `action_std` drift and max per-dimension KL recorded; config matches `resolved_configs.pt` | Crash/NaN; flat topple-baseline through 150 epochs; EV collapse; det/stoch divergence; config mismatch |

**Short-probe diagnostic keys (from plain Mimic `mlp.py` recipe):**

- `eval/gt_error/mean`, `eval/gr_error/mean`, `eval/max_joint_error/mean`
- `critic/explained_variance`
- PPO agent diagnostics: termination distribution, reward components, `action_std`, max per-dimension KL

`knockout/protomotions_ext/` is currently empty — required PPO diagnostics must be verified or implemented before launch, not assumed.

**Uniform path (parallel, not a stand ladder rung):** ≥1 Uniform BVH → convert → left-`_x` rewrite → provenance → admit PASS. Hard stop only for declaring the **production ingestion path** proven. Does not block stand short probe if the mini stand set already clears rungs 0–4.

**Explicit non-claims**

- Short-probe green ≠ PRD Phase 2 stand exit (that requires Mimic idle tracking from perturbed init on a full run).
- Full-gate PASS on a clip ≠ dynamically trackable under PPO.
- Full-gate PASS on a clip ≠ idle/stance semantics (stand membership is a separate predicate).

---

## 5. Work packages (ordered)

Each package has a hard exit before the next begins.

1. **Left-`_x` on-disk rewriter** — correct `lrs` path per invariants (§3.3); emit digest-bound provenance sidecar; verify admit without runtime adapter + visual.
2. **Shared MotionLib factory + preflight** — digest identification, correction-mode selection, provenance verification, admission PASS check; used by training and eval; legacy runtime adapter only for uncorrected artifacts.
3. **Thin robot port** — `configs/robot/soma23.py` wraps PM `soma23`; migrate cwd/asset-root repair from `knockout/eval/harness.py::soma23_robot_config`; shared by experiment module, obs-faithfulness, and eval.
4. **Gate profiles + Stage-1 probes** — versioned thresholds outside experiment module; build probe suite greenfield before rung 3.
5. **Single experiment module** — composition home at `configs/experiment/mimic_stand.py`; `SHORT_PROBE_EPOCHS = 150` with derived `training_max_steps`; plain Mimic recipe + `configure_robot_and_simulator`; Genesis sim params; gate profile selection only.
6. **Stand MotionLib curation** — batch admission workflow; apply physical admission ∩ stand membership; record both predicates per clip; visual-confirmed; provenance attached. Defect-class clips (e.g. motions 1, 4, 7, 9) stay out unless human visual override with written reason.
7. **Blocking admission + Phase 1 gates** — ladder rungs 0–2 via shared factory.
8. **Uniform path smoke** — ≥1 clip convert→rewrite→provenance→admit (may run after step 1, parallel to 3–7).
9. **Short probe** — rung 4; immutable override files copied to run artifacts; record under `runs/`; ledger row only for real training probes per `docs/run-ledger.md` rules.

**Supersedes:** guardrail-hardening plan's temporary retention of runtime correction for legacy eval — corrected artifacts must not use the runtime path; legacy retention is explicit and bounded to uncorrected digests only.

---

## 6. Testing

- **Unit:** rewriter idempotency; provenance present/absent/mismatched; correction-owner mutual exclusivity; experiment module is the sole literal home for composable training values (no duplicated fps/epochs/`action_scale` in tools).
- **Corrupt-input first:** uncorrected MotionLib without legacy path → hard fail; corrected MotionLib with runtime adapter routed → hard fail; wrong backend → fail; provenance digest mismatch → fail.
- **Double-apply:** corrected on-disk + runtime adapter produces detectable failure; legacy + adapter idempotent across two factory initializations.
- **Integration (Genesis):** shared factory preflight; admission + obs-faithfulness assert `backend=="genesis"` on simulator-backed checks.
- **Epoch assert:** pre-launch verification that resolved config yields exactly `SHORT_PROBE_EPOCHS`.
- **No threshold retune** to green the ladder; calibration changes only with attributed mechanism (already done for Phase 5 checks — not reopened here).

---

## 7. Risks

| Risk | Handling |
|---|---|
| On-disk rewrite touches only `dps`/`dvs` | Spec requires `lrs`-path correction; verify via `get_motion_state` **without** runtime adapter |
| Runtime + on-disk correction double-apply | Mutually exclusive owners (§3.3); preflight rejects corrected artifact on legacy path |
| Embedded boolean sentinel stripped on load | Digest-bound provenance sidecar; never rely on keys inside `.motion` payload |
| Mini PASS set ≠ idle/stance | Stand membership predicate separate from physical admission; only motion 0 is clearly idle among first-ten PASS set |
| Admission not enforced on training path | Shared factory mandatory before `build_all_components` |
| Stage-1 probes incomplete for soma23 | Build greenfield before rung 3; never skip |
| Gate thresholds in experiment module | Versioned gate profile only; experiment selects profile id |
| Short-probe diagnostics assumed present | Verify or implement in `knockout/protomotions_ext/` before launch |
| Short-probe "off baseline" underspecified | Implementation plan names the Mimic log key and quantitative band before launch |
| Visual gate uses sparse frames | Full clip or deterministic coverage set (§4 rung 2) |
| BONES-SEED commercial tier still open | Does not block RL training per pipeline §12; blocks shipping derived assets — track as business decision |

---

## 8. Exit signals (this design is done when)

1. Shared MotionLib factory enforces digest-bound provenance and admission PASS on training and eval paths before environment construction.
2. Correction owners are mutually exclusive; double-apply is rejected by preflight.
3. Stand `MotionLib` contains only clips passing physical admission ∩ stand membership; both predicates recorded per clip.
4. `configs/robot/soma23.py` is the single robot-config home for training and eval.
5. Experiment module at `configs/experiment/mimic_stand.py` owns composable training config; gate thresholds live in versioned profiles; `resolved_configs.pt` matches after resolve.
6. Obs-faithfulness + visual gate pass for the stand set.
7. Stage-1 probes built and green; short probe of **150 PPO epochs** is launchable with pre-launch epoch assert.
8. When run, short probe meets rung-4 success criteria including det/stoch eval, termination distribution, reward-component balance, `action_std` drift, and max per-dimension KL — or records a hard-stop verdict.
9. Visual gate uses full-clip or deterministic coverage rendering with recorded artifact and verdict.

**Next after this exit:** full Mimic stand campaign (PRD Phase 2) under a separate plan — perturbed-init tracking as the objective, still no reward retune.

---

## 9. Relationship to parent pipeline

| Parent stage | This design |
|---|---|
| Stage A — motion supply | Rig port + ingestion + on-disk left-`_x` + provenance + stand MotionLib (+ Uniform smoke) |
| Stage B — validation | Promote admission to blocking via shared factory; visual + obs-faithfulness exits |
| Stage C — Mimic stand | **Readiness only** (experiment + ladder through short probe), not Phase-2 completion |
| Stages D–F | Out of scope |
