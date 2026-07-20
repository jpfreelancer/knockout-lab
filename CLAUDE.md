# CLAUDE.md

Operating contract for any agent working in this repo. The rules below are **non-negotiable**. When in doubt, stop and ask — never improvise around them.

## Project

knockout-lab is a humanoid fighting-game policy built on **ProtoMotions** (pinned `d85bc21`, pristine upstream — zero vendor edits) with the **Genesis** simulator (`genesis-world==1.0.0`, `torch==2.5.0`) as the real training and eval backend. **MuJoCo (`mujoco>=3.0`) is the PoseLib FK oracle only — never a stand-in for the training backend.** Motion supply is the **SOMA stack**: the `soma23` humanoid rig (ships inside the vendored ProtoMotions checkout) plus the **BONES-SEED** mocap corpus, ingested via ProtoMotions' own `convert_soma23_to_proto.py` (`motion/convert/`) — rig and data share topology by construction, so there is no retargeting stage. Eval gates are a permanent library under `knockout/eval/`; thin CLIs under `tools/eval/`. The repo-owned robot config (PD gains / `control_info`, derived from the rig) lives in `configs/robot/`; the rig MJCF itself (`soma23_humanoid.xml`) is **not authored in this repo** — it ships inside the vendored ProtoMotions checkout. All ProtoMotions extension points (Genesis simulator, PPO diagnostics, contact-match reward, robot registration) live in the tracked `knockout/protomotions_ext/` and `knockout/envs/` packages, wired via `_target_` / `MdpComponent` / one documented runtime shim — **no edits under `third_party/ProtoMotions/`**.

- **Environment:** WSL2 (Ubuntu). Activate the venv before running anything: `source .venv_wsl/bin/activate`.
- **Headless render:** set `PYOPENGL_PLATFORM=osmesa` before any Genesis scene build (MuJoCo offscreen: `MUJOCO_GL=osmesa`; EGL fails on this WSL2). Genesis's own OSMesa offscreen camera render still fails on this WSL2 (a software-rendering `AssertionError` inside Genesis's vendored `pyrender` fork) — physics/stepping is unaffected; fall back to the MuJoCo visual oracle for rendering only.
- **WSL2 GPU gotcha:** `gs.init(backend=gs.gpu)` fails with `libcuda.so lib not found` unless `LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH` is set (WSL2 ships `libcuda.so`/`libcuda.so.1` as separate files with no unversioned `ldconfig` entry) — persist this in `.venv_wsl/bin/activate`, no `sudo` needed.
- **Tests:** `python -m pytest tests/eval`.
- **Records:** `docs/run-ledger.md` is **training runs only** (an actual PPO/imitation run on the real backend, gated post-training by training-quality metrics + visual). Investigations, spikes, harness/gate bugfixes, and calibration work get their own doc under `docs/superpowers/specs/`, never a ledger row. `docs/lessons-learned.md` is a **generic, project-agnostic** RL-training lessons doc (categorized; no run IDs, paths, or tuned values) — add only reusable lessons there. `docs/eval-gates-catalog.md` catalogs every eval gate by name/purpose/pass-signal — consult it before rebuilding a gate so a past pitfall (e.g. a false-green failure mode) isn't silently reintroduced.
- **Plans/specs:** `docs/superpowers/plans/` and `docs/superpowers/specs/`.

## How to execute plans (non-negotiable)

1. **Follow the approved plan literally.** The specified backend, test, and artifact are requirements, not suggestions. Do not substitute a different approach — not even a "cheaper sufficient" one. The plan already weighed the trade-off.
2. **One task at a time, via the `executing-plans` skill.** Never run tasks in parallel. Never use background subagents to race tasks. If `executing-plans` is unavailable, STOP and report it — do not improvise a substitute.
3. **Full review gate before any task is DONE.** Produce a written map of every plan bullet → concrete evidence (file path, test result, artifact path, backend actually used), and explicitly attest that nothing was substituted or weakened. Only then mark the task DONE.
4. **Never make plan-altering decisions unilaterally.** If you hit friction, or believe a deviation is warranted, STOP and surface it as a decision for the user. Working around it silently — even with a plausible principle — is the failure mode this contract exists to prevent.
5. **Judge exit against the plan's enumerated exit criteria**, never against whether your own tests pass. "My tests are green" ≠ "the plan is satisfied." Green eliminates obvious failure; it does not predict success.

## Technical non-negotiables

- **Gates run on the real backend.** Any gate validating physics, contact, equilibrium, or observation faithfulness runs on **Genesis** — never the MuJoCo CPU eval backend or a shape fixture. A gate on fake physics certifies against fake physics. Assert which backend ran. (`training-execution-protocols.md` §1.)
- **Gates eliminate failure; they never predict success.** "Green" = "no obvious failure found." Pre-training faithfulness gates (config-wired, obs-faithfulness, clip-admission data-correctness) → train → post-training training-quality + visual gate. Never let a green gate stand in for a real behavioral result.
- **Code named by function only.** No phase number, gate id, or task number in any directory, file, module, CLI, or Make-target name. Those are process buckets that get renumbered or dropped; name by what the code does. Gate ids appear only as recorded data (`ProbeResult.step`, `runs/eval/<id>/`, ledger rows).
- **Single source of truth — import, never redefine.** Rig physical truth (joint count/order, limits, geometry, default pose) lives in the **MJCF** (the vendored `soma23_humanoid.xml`); PD gains/damping/effort in `control_info`; runtime hyperparams in the experiment file (confirm they landed in `resolved_configs.pt` — resume ignores `--overrides`). (`clean-code.md`.)
- **Quaternion converted exactly once.** The raw Genesis simulator/entity is **wxyz** (scalar-first — verified empirically with a 60°-yaw test, and matches `GenesisSimulatorConfig.w_last=False`); ProtoMotions' "common"/public API (`get_root_state().root_rot`) is **xyzw**, converted once at the env boundary by `data_conversion`. Only writing a raw entity qpos directly bypasses this and needs wxyz. Never read a position slice as a quaternion. Prefer **projected gravity** for uprightness. (`genesis-protomotions-practices.md`.)
- **Never PD-tether the base** (root DOFs 0–5) — it masks real balance failure. Resolve DOFs by joint name, never by hardcoded position/offset.
- **One canonical layout end-to-end** (`env obs → policy → ONNX → inference`). Permute Genesis DOF order once at the env boundary; never let it leak into the policy or metrics.
- **No reward hand-tuning — imitation replaces it (never reopened).** This project chose imitation precisely to *replace* hand-tuned reward as the objective. NEVER propose, as a performance lever: (a) changing the mimic tracking coefficients or weights (`gt/gr/gv/gav/rh` `coef`/`weight`) — they are inherited reference constants (verify against `third_party/ProtoMotions/examples/experiments/mimic/mlp.py`); (b) adding any hand-designed task/shaping term — `alive`, `flat_orientation`/uprightness, `lin_vel_z`, `ang_vel_xy`, per-joint shaping are all out of bounds by design. **A flat/plateaued metric is NOT a reason to touch reward coefs** — diagnose the layer instead (`lessons-learned.md` §1, §9). Coefs may change ONLY for correctness/faithfulness — realign to the reference recipe, re-derive for the rig's characteristic length-scale, or fix a units/reduction bug — single-variable and attributed as such. To change the reward *shape*, swap to a proven **recipe** — the BeyondMimic σ-based, region-weighted, heading-invariant tracking set (`third_party/ProtoMotions/examples/experiments/mimic/mlp_bm_l2c2.py`, which is **pure PPO** — the successful tracking reference), never a new α or a bespoke term. (AMP/ASE adversarial-style rewards are a *different objective* for style/combat, **not** the mimic-tracking reference — the mimic/BeyondMimic references use `PPOAgentConfig`, no discriminator. Do not conflate.)

## Detailed rules

Always-apply (kept in sync with `.cursor/rules/`):
@.claude/rules/clean-code.md
@.claude/rules/post-run-analysis.md
@.claude/rules/model-tier-routing.md

Scoped — read in full when the work touches them:
- `.claude/rules/genesis-protomotions-practices.md` — touching the robot config, custom MdpComponents, the MJCF rig, the SOMA ingestion pipeline, or ONNX export.
- `.claude/rules/training-execution-protocols.md` — before launching **any** training run (pre-training faithfulness gates, post-training quality gate, ledger entry).

## Current state (2026-07-16)

This is a clean restart of the project, seeded from `knockout-lab` to adopt a new motion-supply front end: the **SOMA stack** (`soma23` rig + BONES-SEED corpus), replacing the retired Mixamo/Blender retargeting pipeline. ProtoMotions + Genesis remain the unchanged training/eval backend, and the reward-imitation and gate-ladder discipline above carries over unmodified.

The pre-training institutional-knowledge audit, the SOMA-stack spike, Phase 1 foundation (motion-lib correction + clip admission), the eval-gate suite build-out and trim, and the full Stand (PRD Phase 2) probe/margin/RSI series are all **complete** — see `docs/run-ledger.md` for the training-run evidence trail and `docs/superpowers/README.md` for pointers into the archived design/implementation detail behind each row. Stand's Phase 2 exit is **claimed, scoped**: deployable tracking + visual pass, with symmetric ±5° roll/pitch recovery both signs; a narrow `roll_-10`/`roll_-15` gap is diagnosed as a property of the reference clip's asymmetric stance, not a rig or training defect (`docs/superpowers/specs/2026-07-15-roll-negative-recovery-asymmetry-diagnostic-design.md`).

**Active work** is locomotion (PRD Phase 3, pipeline Stage C): `docs/superpowers/specs/2026-07-16-locomotion-walk-run-training-design.md` (design) and `docs/superpowers/plans/2026-07-16-locomotion-walk-m1.md` (M1 — single walk clip on the BeyondMimic recipe verbatim, reusing the Stand machinery). Combat (Stages D/E) remains a separate, later spec, blocked on locomotion landing plus clip-admission recalibration, curated combat clips, and a cloud-GPU/license decision.
