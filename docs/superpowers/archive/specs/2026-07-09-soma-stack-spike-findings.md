# SOMA-Stack Spike: Findings & GO/NO-GO

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

**Date:** 2026-07-09
**Spec:** `docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md`
**Plan:** `docs/superpowers/plans/2026-07-09-soma-stack-spike-execution-plan.md`

## Gate 0 — Rig ships

Already passed per the spec (§2) — `soma23_humanoid.xml` confirmed physics-ready, cloned at `third_party/ProtoMotions` pin `d85bc21`.

## Gate 1 — Genesis replay

### 1a (shipped mini clip): **FAIL**

Backend asserted: Genesis (`GenesisEvalSession.setup()`'s own assertion). Artifacts: `runs/soma_replay_probe/shipped_mini/` (absolute path: `/home/annguyen/src/knockout-lab-v2/runs/soma_replay_probe/shipped_mini/`).

Replay target: motion index 0 of `soma23_bones_seed_mini.pt` (61-motion mini `MotionLib`). Exit code 1.

| Check | Passed | Evidence (verbatim) |
|---|---|---|
| `finite_motion_data` | yes | all fields finite |
| `bone_length_invariant` | yes | `max_deviation_m`: 4.77e-07 |
| `self_penetration_within_bound` | **no** | offending pairs: Chest/LeftHand, RightFoot/LeftFoot, RightFoot/LeftToeBase, RightToeBase/LeftFoot, RightToeBase/LeftToeBase; `min_clearance_m`: -0.077 |
| `load_fidelity_to_reference` | **no** | `max_error_rad`: 2.361, `mean_error_rad`: 0.172 (threshold 0.01) |
| `foot_slide_within_bound` | **no** | `max_slide_m_per_frame`: 5.706 (threshold 0.03) |
| `root_xy_within_foot_stance_hull` | **no** | 35 offending frames |
| `foot_up_axis_near_vertical` | **no** | `max_tilt_deg`: 74.24 (threshold 20) |
| `joint_angles_within_generic_ceiling` | **no** | offending DOFs: RightForeArm_z, LeftForeArm_z; `max_abs_angle_rad`: 2.759 |
| `left_right_sides_not_swapped` | **no** | mismatched: LeftShoulder/RightShoulder, LeftHand/RightHand, LeftLeg/RightLeg, LeftFoot/RightFoot |

No render artifacts — admission failed before `--render-dir` ran (`admit_clips.py` only renders on pass).

Full JSON: `runs/soma_replay_probe/shipped_mini/clip_admission_20260709-100207/result.json`

### 1b (Kimodo NPZ, zero-download mechanical proof — NOT BONES-SEED-provenanced): **FAIL (expected)**

Confirms converter → `.motion` → `MotionLib` → Genesis → suite pipeline is mechanically sound. Exit code 1.

| Check | Passed | Evidence (verbatim) |
|---|---|---|
| `finite_motion_data` | yes | all fields finite |
| `bone_length_invariant` | yes | `max_deviation_m`: 3.87e-07 |
| `self_penetration_within_bound` | yes | `min_clearance_m`: 0.032, no offending pairs |
| `load_fidelity_to_reference` | yes | `max_error_rad`: 0.0 |
| `foot_slide_within_bound` | **no** | `max_slide_m_per_frame`: 3.134 |
| `root_xy_within_foot_stance_hull` | **no** | 42 offending frames |
| `foot_up_axis_near_vertical` | **no** | `max_tilt_deg`: 25.32 |
| `joint_angles_within_generic_ceiling` | yes | `max_abs_angle_rad`: 1.899 |
| `left_right_sides_not_swapped` | **no** | mismatched: LeftShoulder/RightShoulder, LeftHand/RightHand, LeftLeg/RightLeg, LeftFoot/RightFoot |

No render dir — admission failed as expected. Flagged as an open, unresolved question: whether this reflects the one Kimodo sample clip, the NPZ conversion path, or `left_right_sides_not_swapped` sensitivity on generated content — not fixed in this spike.

Full JSON: `runs/soma_replay_probe/kimodo_self_converted/clip_admission_20260709-100242/result.json`

### 1c (raw BONES-SEED BVH clip): **Not executed**

`HF_TOKEN` is set in the environment, but download of gated content failed with `GatedRepoError: 401 Unauthorized` on `soma_uniform.tar.gz`. `list_repo_files` returns 541 entries (including `soma_uniform.tar.gz`) but individual `soma_uniform/bvh/*.bvh` paths are not listed — motion clips appear to ship inside the tarball, not as individually addressable HF files as the plan script assumed. License acceptance / token scope could not be verified from this environment. No substitute clip was used.

## Gate 2 — Integration cost

- **Pin:** `d85bc211ee7ab6cc3cd045609c23a7c6bafb920e`, cloned and `pip install -e`'d; `protomotions 3.1` from `third_party/ProtoMotions`.
- **Patches:** no `.patch` files outside `third_party/` — prior project's vendor patches superseded by runtime monkeypatches in `knockout/eval/harness.py` (zero vendor edits).
- **Full eval suite:** 39 passed / 1 failed on the real Genesis backend (`python -m pytest tests/eval -v`). The single failure is `test_admit_clips_cli_render_dir_writes_two_mp4s` / `test_render_front_and_side_writes_two_mp4s` — pre-existing WSL2 MuJoCo offscreen render failure (`OpenGL ARB_framebuffer_object required`), unrelated to this spike's code changes.
- **DOF:** 66 actuated + 6 root — materially higher-dimensional than a typical ~21-DOF locomotion rig; no in-project prior rig to diff against (clean restart).

## Gate 3 — Data fit / licensing

- **Eligibility:** binary gate (Academic User or <$1M-revenue Qualifying Startup use the open license; else paid license from `licensing@bones.studio`) — **which tier this project qualifies under is an open business decision, not resolved by this spike.**
- **RL training carve-out:** license §6 explicitly permits training control policies against the dataset regardless of tier (per audit finding #5).
- **Combat coverage:** "Martial Arts" = 20/142,220 (0.014%) in published category table (audit finding #6); 1/61 keyword match in shipped mini clip (walk/turn, not a strike); weapon-idle/locomotion sub-category exists as combat-adjacent posture only.
- **HF gating confirmed live:** dataset page still requires *"agree to share your contact information"* (2026-07-09 curl check).

## Implementation notes (this spike's code deliverables)

Tasks 1–4 landed in repo:

- `knockout/eval/body_geometry.py` — MJCF-derived radii and `<contact><exclude>` pairs
- `self_penetration_within_bound` in `knockout/eval/checks/clip_kinematics.py`, wired into `suites/clip_admission.py`
- `--run-root` on `tools/eval/admit_clips.py`
- Sibling-pair exclusion added to `self_penetration_within_bound` (bodies sharing the same parent) — required so the standing-pose synthetic fixture and rest-pose branching joints (Neck1 + shoulders under Chest) are not false-flagged by coarse bounding spheres; parent-child and MJCF exclude pairs alone were insufficient.

## Verdict

**NO-GO** — Gate 1 kill trigger hit: the shipped mini `MotionLib` clip (motion index 0) fails 7/9 admission checks on Genesis, including load fidelity and handedness. Gate 1c (raw BONES-SEED BVH provenance) was not executed due to HF gated-access failure. Gate 2 integration cost is low (pin bump tractable, no vendor patches). Gate 3 licensing tier and combat-data coverage remain unresolved business/data questions.

This is **not** a pipeline-mechanics failure — the suite runs end-to-end and correctly surfaces defects — but it is a **NO-GO on adopting the shipped mini corpus as validated motion supply** without further investigation (which motion indices pass, whether failures are clip-specific or systemic, and completing Gate 1c once HF access is confirmed).

## Open decisions for the user (not resolvable by this spike)

1. BONES-SEED licensing tier (Academic User / Qualifying Startup / paid license) — a business fact.
2. Complete Gate 1c: accept HF license with a token that can download `soma_uniform.tar.gz`, extract one BVH, run `convert_soma23_bvh_to_proto.py`.
3. Investigate Gate 1a failures on the shipped mini clip — are other motion indices clean? Is `left_right_sides_not_swapped` miscalibrated for soma23's lateral axis? Is `load_fidelity_to_reference` exposing a Genesis replay bug?
4. Whether Task 5's Kimodo-sample admission failure warrants further investigation before trusting the suite on generated (non-BONES-SEED) content.
5. Whether to proceed with `soma23` adoption given the above, or hold/NO-GO on motion-supply front-end swap.
6. `runs/soma_replay_probe/` artifacts are gitignored (`runs/` in `.gitignore`) — decide whether spike deliverables should be force-tracked or referenced by absolute path only (current findings doc uses absolute path).
