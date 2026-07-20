# Spike: SOMA-stack whole-fit evaluation

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

**Date:** 2026-07-07
**Branch:** `spec/soma-stack-spike` (off `main`)
**Type:** Time-boxed spike — investigation, not a feature. Terminal deliverable is a **GO/NO-GO report backed by real-backend (Genesis) evidence**, not production code.
**No fixed timebox** — effort is bounded by the gate ladder below (each gate either kills the spike or unlocks the next), not by a day count.

---

## 1. Motivation

KnockoutLab's motion supply currently runs **Mixamo FBX → Blender (`motion/retarget/`) → custom MJCF rig (`assets/rig/knockout_fighter.xml`)**. That path was a partially-unsolved struggle (`docs/run-ledger.md`, Task 9): cross-skeleton retargeting produced reflection/handedness bugs, arms self-crossing the torso, and surfaced an elbow-axis rig defect. The Mixamo half of clip admission (F3) is only narrowly closed for a near-straight standing pose; bent-elbow / combat fidelity is unproven.

The **NVIDIA + Bones Studio ecosystem** (announced GTC 2026) offers an alternative front-end: the **SOMA canonical humanoid skeleton**, the **BONES-SEED** mocap corpus (142k annotated clips, authored *on* the SOMA skeleton), and the **NVIDIA SOMA Retargeter**. The core appeal: if our rig **is** the SOMA topology, BONES-SEED is topology-native and the entire cross-skeleton retarget failure class disappears.

This spike evaluates that whole stack as a candidate **replacement** for Mixamo + Blender + `knockout_fighter.xml`, feeding the unchanged ProtoMotions / Genesis back half.

## 2. What actually ships (verified 2026-07-07)

Inspected in the ProtoMotions clone at `/home/annguyen/src/knockout-lab/third_party/ProtoMotions/` (commit `b93d29c`, 2026-05-02 — **not** the `v3.1` tag itself; `v3.1` points to an earlier commit, `494e54d`. `b93d29c` self-reports as package version `3.1` via `setup.py`, which is the likely source of the "tag v3.1" mislabel. Corrected per `docs/superpowers/specs/2026-07-08-institutional-knowledge-audit.md` §2; `knockout-lab-v2` has since bumped its own pin further, to `d85bc21`, per that audit's §3):

| Asset | Path (under the ProtoMotions clone) | Verified facts |
|---|---|---|
| **Physics rig** | `protomotions/data/assets/mjcf/soma23_humanoid.xml` | 23 bodies, `freejoint` root, **66 actuated DOF** (3 hinges x/y/z per movable body), sphere/capsule/box **collision** geoms, `<contact>` excludes for adjacent bodies, `<motor gear='50'>` actuators. **Mass/inertia auto-derived from geom `density='1000'`** (no explicit `<inertial>`; `<compiler coordinate="local"/>` → inertia-from-geom). **Physics-ready.** |
| Physics USD | `protomotions/data/assets/usd/soma23_humanoid_flat/…_physics.usd` | Alternate physics representation (IsaacLab-oriented); not needed for Genesis. |
| **Sample motion** | `data/motion_for_trackers/soma23_bones_seed_mini.pt` | ~26 MB pre-built ProtoMotions `MotionLib` of a BONES-SEED subset, already matched to `soma23`. |
| **Converters** | `data/scripts/convert_soma23_{to,bvh,npz}_proto.py` | Convert **`SOMASkeleton77`** source (`joint_rot_mats` (T,77,3,3) local rotations + `posed_joints` (T,77,3), **y-up**) → ProtoMotions, **subselecting 77→23 bodies** (drop hands/fingers/face/toe-ends) and converting **y-up→z-up**. Apache-2.0. |

**Consequences of these findings:**
- The "does a physics-ready SOMA rig ship?" gate (originally the spike's kill-gate) is **already answered YES**.
- `soma23` reconciles the "30-joint" question: SOMA has 30-joint / 77-joint variants; BONES-SEED is `SOMASkeleton77`; the physics rig is a **23-body reduction**, and the ship converter maps 77→23. **Rig and data share topology by construction** — the exact property the Mixamo path lacked.
- **The NVIDIA SOMA Retargeter is off the critical path.** It maps SOMA → a *different-topology robot* (Unitree G1). Our target is SOMA topology, and ProtoMotions ships its own 77→23 converter. The retargeter is retained only as a **contingency** (see §8).

## 3. Central question & hypothesis

> **Do the ship-provided SOMA pieces (`soma23_humanoid.xml` + a BONES-SEED `MotionLib`) actually run end-to-end on *our Genesis backend*, cleanly enough to replace `knockout_fighter.xml` + the Mixamo/Blender path — and at what integration cost?**

**Hypothesis:** Because rig and data are topology-matched by construction and the converters/rig ship pre-built, a BONES-SEED clip will **kinematically replay in Genesis via ProtoMotions** and pass our clip-validity probe, with no reflection/handedness/frozen-limb failures — making SOMA a viable front-end replacement. The remaining risk is **integration**, not motion fidelity: (a) our stack pins an older ProtoMotions and (b) the assets are proven under ProtoMotions' backends generally, not Genesis specifically.

## 4. Non-negotiables (from `CLAUDE.md` / rules)

- **The validity gate runs on Genesis** — never MuJoCo CPU eval or a shape fixture. The spike must **assert which backend ran**. A green replay on the wrong backend is not evidence. (`training-execution-protocols.md` §1.)
- **Gates eliminate failure; they do not predict success.** A clean kinematic replay proves the clip *sits on the rig*; it does **not** prove a fighting policy is trainable on it. Say so.
- **SOMA Retargeter / Newton / Warp run offline preprocessing only.** Genesis stays the training/eval backend. Newton is never proposed as a trainer.
- **Single source of truth:** if `soma23` is adopted, its `KinematicInfo` is extracted from `soma23_humanoid.xml` (joint count/order/limits/geometry), PD gains from its `<actuator>`/joint stiffness — never hand-restated. Quaternion converted exactly once (raw Genesis entity is wxyz; ProtoMotions' common API is xyzw, converted once at the env boundary — corrected per `docs/superpowers/specs/2026-07-08-institutional-knowledge-audit.md` §1). Never PD-tether the root DOFs.
- **Name by function; one folder per run** (`runs/`). No gate ids in file/dir names.
- **Evidence before "done":** every gate verdict cites a file path / probe JSON / render / real backend used.

## 5. Gate ladder

Cheap → expensive. A failed gate is a hard stop with a recorded verdict; the spike does **not** work around a failed gate silently (surface it as a decision — `CLAUDE.md` rule 4).

| Gate | Question | Pass signal | Kill trigger |
|---|---|---|---|
| **0 — Rig ships** | Physics-ready SOMA MJCF exists? | ✅ **Already passed** — `soma23_humanoid.xml` (collision + actuators + density-derived mass). | — |
| **1 — Genesis replay** | Does `soma23` + a BONES-SEED clip kinematically replay **on Genesis via ProtoMotions**? | Clip loads; kinematic replay runs on **Genesis** (asserted, not assumed); **clip-validity probe** passes — no foot-slide beyond bound, no self-penetration, pose-error within bound; front+side render is a coherent humanoid. | Cannot load/replay on Genesis after honest effort; or replay shows penetration / limb inversion / gross foot-slide → SOMA data not Genesis-usable as-shipped. |
| **2 — Integration cost** | What does adopting `soma23` cost our stack? | Documented: pin bump **8b183c6 → v3.1 (`b93d29c`)** attempted; whether our two patches (`0001-fix-genesis-phase-0-integration`, `0002-add-knockout-fighter-factory`) still apply; whether `knockout_fighter.xml` is retired for `soma23`; DOF-count delta (current rig vs 66-DOF SOMA) and its training-cost implication. | Pin bump breaks Genesis integration irrecoverably within scope → SOMA not adoptable without a larger migration; record as the finding. |
| **3 — Data fit** | Is BONES-SEED usable for a **fighting** game, legally? | `bones_seed_mini` contents catalogued for fight-relevance (guard/strike/footwork present or absent); **license** for the full corpus confirmed to permit our commercial use. | License blocks commercial use, or corpus lacks combat motion and has no licensable expansion → data unfit regardless of pipeline. |

## 6. PoC procedure (Gate 1, the empirical core)

Target rig: **`soma23_humanoid.xml`** (the shipped physics SOMA rig). No rig authoring — Gate 0 is free.

1. **Make the assets reachable from this worktree.** The ProtoMotions clone lives under the main checkout; wire it in per the repo's editable-install convention (`pip install -e third_party/ProtoMotions` after the pin decision in Gate 2) — do **not** copy assets around or hand-edit the main checkout.
2. **Load the shipped MotionLib.** Use `soma23_bones_seed_mini.pt` directly first (fastest path to a Genesis replay); it is already ProtoMotions-format and `soma23`-matched.
3. **Kinematic replay in Genesis.** Drive `soma23_humanoid.xml` + the MotionLib through ProtoMotions' motion visualizer / kinematic-replay path on the **Genesis** backend (`PYOPENGL_PLATFORM=osmesa`). **Assert the backend is Genesis** in the run log.
4. **Run the clip-validity probe** (our existing `knockout/eval` probe #9 semantics): foot-slide, self-penetration, limb-length sanity, pose-error bound.
5. **Render front + side** (fall back to the MuJoCo FK/visual oracle for the *render only* if the Genesis offscreen camera still fails on this WSL2 — as documented for P3 in the ledger; the physics/validity check itself stays on Genesis).
6. **Run our own conversion.** Exercise `convert_soma23_to_proto.py` on at least one raw `SOMASkeleton77` BONES-SEED clip (not just the shipped `soma23_bones_seed_mini.pt`) to confirm *we* can independently produce a valid `soma23` MotionLib from source data — required, not optional: consuming only the pre-built mini `.pt` proves the rig/mini-data pairing works but never exercises the converter we'd actually depend on for any clip outside that mini subset. Feed the self-converted clip back through steps 3–5 (Genesis kinematic replay, clip-validity probe, render) so it is verified exactly like the shipped mini clip, not just "produced."

## 7. Deliverables

All PoC artifacts in **one run folder** under `runs/` (name by function, e.g. `runs/soma_replay_probe/`):
- Clip-validity **probe result JSON** for the shipped mini clip AND for the self-converted clip (with the asserted backend field = Genesis, both runs).
- Replay **mp4** (front + side) for both clips.
- The shipped MotionLib `.pt` used, and the self-converted MotionLib `.pt` produced by `convert_soma23_to_proto.py` (§6 step 6).

Written outputs:
- **GO/NO-GO findings doc** under `docs/superpowers/specs/` (or a dedicated findings file) — each gate verdict with its evidence path.
- **One `docs/run-ledger.md` row** (Run | Change | Key result | Verdict) + a Decisions entry (confirmed facts, what was ruled out, next-step decision). No proposals in the ledger.
- **Gap list:** pin-bump/patch outcome, Genesis-vs-other-backend result, license status, fight-data coverage, DOF-count/training-cost implication.

## 8. Tool decision — converter vs retargeter

**DECISION (2026-07-07): use ProtoMotions' `convert_soma23_to_proto.py`; the NVIDIA SOMA Retargeter is contingency-only.**

The two are not the same class of tool for our target:

| | ProtoMotions `convert_soma23_to_proto.py` | NVIDIA SOMA Retargeter |
|---|---|---|
| Operation | **Subselect** `SOMASkeleton77` → 23 `soma23` bodies + y-up→z-up + package | **Cross-topology IK retarget** SOMA → a *different* robot (Unitree G1) + feet-stab + proportion scaling |
| Correct when | Target shares SOMA topology (**ours does** — `soma23` ⊂ `soma77`) | Target is a *non-SOMA* skeleton/proportions |
| Output | ProtoMotions **MotionLib `.pt`** (what our trainer reads) | Robot **CSV for G1** (wrong target + format) |

**Rationale (mechanism, not preference):** `soma23` is a strict subset of the `SOMASkeleton77` source, so the mapping is a deterministic **subselection + coordinate convert — not a retarget** (no IK, no scaling). Running the SOMA Retargeter here would add an unnecessary IK/scaling solve over a trivial mapping and **re-introduce the cross-topology error class (reflection / handedness / foot-slide) that adopting SOMA is meant to eliminate**.

**The SOMA Retargeter enters scope only if** we deliberately target a **non-SOMA rig** — e.g. a custom-proportioned / stylized fighter whose proportions differ from the SOMA uniform skeleton, needing the retargeter's scaling + feet-stabilization. For the shipped `soma23` uniform rig it is **unnecessary**, and confirming that is itself a spike finding — not a component to build around.

**This decision is contingent on the rig decision (§11):** *adopt `soma23`* ⇒ ProtoMotions converter; *keep a custom rig* ⇒ SOMA Retargeter. Revisit if the rig decision changes.

## 9. Out of scope (YAGNI)

- **No training run**, no policy, no ONNX export. Kinematic replay only.
- **No full-corpus ingest.** The `mini` subset plus at least one self-converted raw clip (required, §6 step 6) is sufficient for the fit question — not the full corpus.
- **No production rig migration.** Deciding *whether* to adopt `soma23` is in scope; executing the migration (retiring `knockout_fighter.xml`, rebuilding configs, re-tuning PD gains for 66 DOF, re-running the F-gate ladder) is a follow-on project.
- **Newton/Warp as a training backend** — never.

## 10. Risks & open questions

- **Backend faithfulness (highest).** The assets are proven under ProtoMotions generally; Genesis specifically is unproven. A replay that only works on IsaacLab is a NO for us. → Gate 1 asserts Genesis.
- **Pin bump blast radius.** v3.1 is materially newer than our `8b183c6` pin; our Genesis-integration patch may not apply. → Gate 2.
- **Loose joint limits & generic gains.** `soma23` joints are `range='-180 180'` (effectively open) with generic stiffness (800/400/200); these are ProtoMotions' stock humanoid values, **not** tuned for a fighter. Relevant to any future training, not to the kinematic replay — flag, don't fix here.
- **DOF jump.** 66 actuated DOF (3-per-joint) is a higher-dimensional control problem than our current rig; training cost/quality implication to note.
- **Fight-data coverage / license.** BONES-SEED is robotics-motion-oriented (locomotion, everyday, object interaction); combat coverage is now quantified, not unverified — the published dataset card's category breakdown shows a dedicated "Martial Arts" category of only 20 motions out of 142,220 (~0.014%), with some additional combat-adjacent content plausibly hiding under "Other"/"Sport" (`docs/superpowers/specs/2026-07-08-institutional-knowledge-audit.md` §6). Licensing is a binary eligibility gate (Academic User, or a Qualifying Startup under $1M annual revenue — else a paid license) with an explicit §6 carve-out permitting RL control-policy training regardless of tier; which tier this project/company qualifies under remains an open business decision (audit §5). → Gate 3.
- **False-green.** A clean kinematic replay eliminates the "clip doesn't sit on the rig" failure; it does **not** predict a trainable fighting policy. The verdict must not overclaim.

## 11. Decisions locked during brainstorming

- Spike goal = **whole-stack fit** as an end-to-end replacement candidate.
- Depth = **hands-on PoC to a Genesis kinematic replay** (real-backend evidence).
- Target rig = the **shipped `soma23` physics MJCF** (SOMA topology adopted as our rig; `knockout_fighter.xml` slated for retirement pending the verdict).
- **Retargeter demoted to contingency** (SOMA-native data + SOMA rig ⇒ no cross-topology retarget).
- **Tool decision (§8): ProtoMotions `convert_soma23_to_proto.py` over the NVIDIA SOMA Retargeter** — subselection, not retarget, for a same-topology target; retargeter is contingency-only, gated on the rig decision.
- Originally-specified "report gap, stop if no physics rig ships" — **moot**: the rig ships (Gate 0 free).
- **No fixed timebox**; the gate ladder bounds the effort.

## 12. GO / NO-GO verdict rule

- **GO** if: Gate 1 passes on Genesis (clip replays, validity probe clean) **and** Gate 2 shows the pin bump / integration is tractable **and** Gate 3 confirms fight-relevant, licensable motion.
- **NO-GO** if any gate hits its kill trigger — recorded with the evidence that killed it.
- **PARTIAL** verdicts are allowed and expected (e.g. `GO on pipeline; data-coverage unresolved`), tagged per the ledger convention.
- Every verdict cites real-backend evidence. Green ≠ success.
