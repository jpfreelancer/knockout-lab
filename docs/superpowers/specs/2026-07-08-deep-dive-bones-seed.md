# Deep-dive: BONES-SEED corpus + `soma23` converter mechanics

**Date:** 2026-07-08
**Source:** fresh clone at `third_party/ProtoMotions/` (pinned `b93d29c`) — `data/motion_for_trackers/soma23_bones_seed_mini.pt`, `data/scripts/convert_soma23_to_proto.py`, `convert_soma23_bvh_to_proto.py`, `convert_soma23_npz_to_proto.py`, `contact_detection.py`, `motion_filter.py`, `data/soma/standard_t_pose_global_offsets_rots.p`. Licensing-tier findings are covered in full in the institutional-knowledge-audit doc (finding #5) and referenced, not repeated, here — this doc is the technical/mechanics + hands-on combat-coverage deep-dive.

---

## 1. No separate setup needed — confirmed directly, not assumed

`git clone` of ProtoMotions at `b93d29c` alone brings in, with zero extra install:

- `protomotions/data/assets/mjcf/soma23_humanoid.xml` (the rig)
- `data/soma/standard_t_pose_global_offsets_rots.p` (T-pose global-rotation-offset tensor, shape `(77, 3, 3)`, one 3×3 rotation per `SOMASkeleton77` joint — loaded by `convert_soma23_bvh_to_proto.py:90-91` with an explicit shape assertion)
- All three converter scripts (`convert_soma23_to_proto.py`, `convert_soma23_bvh_to_proto.py`, `convert_soma23_npz_to_proto.py`) plus their shared helpers (`contact_detection.py`, `motion_filter.py`)
- A **shipped mini `MotionLib`**, `data/motion_for_trackers/soma23_bones_seed_mini.pt` (26 MB) — already-converted, ready-to-train-on BONES-SEED clips, retargeted onto `soma23`, requiring no BONES-SEED download, no HuggingFace account, and no conversion step to start training/evaluating against.

This confirms `README.md`'s claim exactly as stated — no separate SOMA-X repo or extra install step is needed for the shipped assets.

## 2. Shipped mini `MotionLib` — inspected directly

Loaded `soma23_bones_seed_mini.pt` with `torch.load(..., weights_only=False)` and inspected its structure directly (not assumed from any doc):

- **Format:** a flat dict of concatenated-motion tensors — `gts`/`grs`/`gvs`/`gavs` (global translations/rotations/velocities/angular velocities), `dvs`/`dps` (DOF velocities/positions), `contacts`, `lrs` (local rotations), plus per-motion metadata: `length_starts`, `motion_num_frames`, `motion_lengths`, `motion_dt`, `motion_weights`, `motion_files`.
- **Contents:** **61 motions**, **12,629 total frames** at 30 fps (`gts.shape == (12629, 23, 3)`, 23 bodies matching `soma23`), **≈419 seconds (7 minutes)** of total motion, individual clip lengths ranging ~4-15 seconds.
- **Provenance path embedded in `motion_files`:** original source paths look like `.../nvr_torontoai_humanmotionfm/.../nova23_proto/chunk_00/<date>/<clip_name>__A<id>[_M].motion` — confirms these originate from NVIDIA's internal BONES-SEED-derived retargeting pipeline (internal codename `nova23_proto`), already run through the exact `SOMASkeleton77`→`soma23` conversion documented in the converter scripts, and shipped pre-converted for anyone using this ProtoMotions checkout.

## 3. Converter mechanics — confirmed directly from source, in exact pipeline order

Both converters (`convert_soma23_to_proto.py` for `.npy` pairs, `convert_soma23_bvh_to_proto.py` for raw `.bvh`, `convert_soma23_npz_to_proto.py` for Kimodo `.npz` output) share the same core steps:

1. **Subselection**: raw input is the full 77-joint `SOMASkeleton77` (`local_rot_mats`/`posed_joints`, shape `(T, 77, ...)`); indexed down to the 23 `soma23` MJCF bodies via `SOMASKEL77_TO_MJCF_INDICES` (see the soma23 deep-dive doc §1 for the full resolution of this 77→23 relationship, including a vendor-code docstring inconsistency found along the way).
2. **T-pose re-expression** (BVH path only, since BVH zero-poses vary per mocap actor/rig while `.npy`/`.npz` sources are already T-pose-normalized upstream): `change_tpose` applies the precomputed `standard_t_pose_global_offsets_rots.p` per-joint global rotation offsets so all motions share one consistent rest pose before FK — necessary because "BVH zero-pose != T-pose" (per the script's own docstring).
3. **Forward kinematics via `soma23`'s own `KinematicInfo`**: `compute_forward_kinematics_from_transforms` runs FK on the subselected local rotations using the *`soma23` MJCF's own kinematic tree* (not the original 77-joint tree) to get global rotations in the y-up source frame — this is a genuine re-FK against the physics rig's actual joint hierarchy, not a naive pass-through of the source data's global poses.
4. **y-up → z-up coordinate conversion**: two fixed corrective quaternions (`rot1`: -90° about X, `rot2`: -90° about X + 180° about Y) are composed onto every body's global rotation and the root position, converting from the mocap source's y-up convention to Genesis/MuJoCo's z-up convention. This is a **fixed, one-time, deterministic transform**, not a per-clip heuristic.
5. **Re-derive local rotations, DOF values, and velocities from the corrected global rotations** (`compute_joint_rot_mats_from_global_mats`, `extract_qpos_from_transforms` with `multi_dof_decomposition_method="exp_map"`, `compute_angular_velocity`) — i.e. the final `.motion` file's DOF/velocity data is **re-derived from FK-corrected globals**, not a direct copy of the source rotation data.
6. **Contact-label derivation** (`contact_detection.py`): a simple **per-body ground-contact heuristic** — a body is labeled "in contact" when both its velocity magnitude is below a threshold (`vel_thres`, default 0.1-0.15 m/s) AND its height is below a threshold (`height_thresh`, default 0.08-0.1 m) — i.e. "low and slow" = touching the ground. **Important scope note:** this is a foot/body-vs-*ground* contact label (feeding the Mimic reward's `contact_match_rew` term per the ProtoMotions deep-dive), not a general body-vs-body strike/hit-detection signal — a fighting game's opponent-contact detection is a separate mechanism this project would need to build (per `CLAUDE.md`'s "contact-match reward" extension point in `knockout/protomotions_ext/`), not something this ground-contact heuristic already provides.
7. **Motion quality filter** (`motion_filter.py`, `passes_exclude_motion_filter`): excludes a clip entirely if *any* frame has a body below `min_height_threshold` (mocap penetrating the floor), *any* frame-to-frame global displacement exceeds `max_velocity_threshold` (mocap velocity spikes/artifacts, computed via finite difference specifically to avoid being fooled by the smoothed `rigid_body_vel`), *any* DOF velocity exceeds `max_dof_vel_threshold`, or the motion stays airborne (all bodies above a low height threshold) for more than `duration_height_seconds` consecutive seconds. **Relevant risk for combat content specifically:** the airborne-duration filter (default 0.6-1.0s depending on caller) will reject motions with sustained elevation — this could filter out legitimate combat moves with a real airborne component (flying/jump kicks, extended leaps) alongside its intended purpose of catching mocap floor-tracking failures. Worth re-checking this filter's threshold specifically if/when curating any jump-kick-style combat clips in the future, rather than assuming the default is combat-content-safe.

## 4. Combat-content coverage — the published category count, now cross-checked against a hands-on sample

The institutional-knowledge-audit doc (finding #6) already quantified this from BONES-SEED's published dataset-card category table: **"Martial Arts" = 20 motions out of 142,220 (0.014%)**, no dedicated "Combat" category. This deep-dive adds a **second, independent, hands-on data point** from the shipped mini `MotionLib` itself (61 clips, not curated for any particular content type — includes idle/walk/jog/dance/emotion/prop-handling clips):

- Searched all 61 shipped clip names for combat-related keywords (`punch|kick|fight|combat|martial|box|jab|hook|uppercut|block|dodge|spar|attack|strike`, case-insensitive): **exactly 1 match** — `tired_combat_turn_walk_start_270_R_001__A374.motion`, which by its own name is a *walking/turning* clip performed in a "combat" stance/context, not a strike, block, or attack motion itself.
- **New nuance found in this sample, not previously noted anywhere in the repo:** several clips involve **weapon-handling idle/locomotion**, not pure unarmed combat but combat-*adjacent*: `sword_shield_walk_pass_ff_start_090_R_001`, `spear_quickstep_turn_idle_360_R_003`, `gun_crouch_idle_to_gun_idle_R_001`, `rifle_idle_R_002`, `finger_gun_whole_body_R_003`. These are guard-stance/prop-locomotion clips (walking with a sword+shield, idling with a spear or rifle) — potentially useful as a starting reference for combat-ready *posture and weight-shifting* even though they contain no strikes, and worth flagging as a distinct sub-category from "Martial Arts" that the published category table's 20-motion figure would not capture (these are likely tagged under "Sport"/"Other"/a prop-handling category, not "Martial Arts").
- **This independent 1/61 (≈1.6%) sample is consistent with, and reinforces, the audit's 0.014%-from-published-table finding**: true strike/attack content is vanishingly rare in this corpus by both measures. The weapon-idle/locomotion clips are a real but distinct asset class — useful for stance/posture priors, not a substitute for actual strike motion data.

**This does not change the audit's risk verdict** (real, sized risk requiring curation across loosely-related categories, a paid expanded-corpus license, or a generative supplement) — it strengthens it with a second, hands-on, independently-collected data point and surfaces one concrete new lead (weapon-idle clips) for future curation work.

## Summary

| Question | Answer | Evidence |
|---|---|---|
| Extra setup needed for shipped assets | None — rig, T-pose offsets, converters, and a ready-to-train mini `MotionLib` all ship in the vendored checkout | direct file listing at `b93d29c` |
| Shipped mini `MotionLib` size | 61 motions, 12,629 frames @ 30fps, ≈419s total | `torch.load` inspection |
| Conversion pipeline | Subselect 77→23 → (BVH only) T-pose re-express → re-FK on `soma23`'s own kinematic tree → y-up→z-up → re-derive DOF/vel from corrected globals → ground-contact heuristic label → quality filter | direct read of all 3 converter scripts + shared helpers |
| Contact label scope | Per-body **ground** contact only (low+slow heuristic) — not a body-vs-body strike/hit-detection signal | `contact_detection.py` |
| Quality filter combat risk | Airborne-duration filter could reject legitimate sustained-airborne combat moves (flying/jump kicks) alongside intended mocap-artifact rejection | `motion_filter.py` |
| Combat coverage (published) | "Martial Arts" = 20/142,220 (0.014%) | audit finding #6, BONES-SEED dataset card |
| Combat coverage (hands-on sample) | 1/61 (≈1.6%) name-matched "combat", and it's a walk/turn clip, not a strike | this doc, direct keyword search on shipped clip names |
| New lead | Weapon-handling idle/locomotion clips (sword/shield, spear, gun/rifle) — combat-adjacent posture data, distinct from "Martial Arts" tag | this doc, direct clip-name inspection |
