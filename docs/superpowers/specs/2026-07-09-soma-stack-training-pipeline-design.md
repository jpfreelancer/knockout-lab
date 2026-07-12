# SOMA-Stack Training Pipeline — Design

**Date:** 2026-07-09
**Status:** Design (for review)
**Owner:** ML / training
**Supersedes/fills:** the "dedicated training-pipeline spec" the PRD (§8, §10) says does not yet exist for the SOMA stack.

---

## 1. Purpose & scope

This document describes **how a Knockout Lab fighter policy is trained offline**, end to end, on the SOMA motion stack.

In one sentence:

> **Motion clips (BONES-SEED) become a validated motion library, which trains a stand/walk foundation, then a frozen combat-skill space, then a single build-and-stat-conditioned "brain" that is exported to ONNX for the game server to run.**

**In scope:** everything from raw mocap to an exported ONNX policy — motion supply, motion validation, and the three training layers (Mimic → ASE → MaskedMimic).

**Out of scope (covered elsewhere):** the fight-resolution server, trajectory delivery, and the Godot client (PRD §8); on-device inference (PRD §11); reward hand-tuning (abandoned by design — see §12).

**Audience:** anyone who needs to understand the pipeline without reading the ProtoMotions source. Deep technical evidence lives in the deep-dive docs referenced throughout.

---

## 2. The stack at a glance

Five pieces, each with one job:

| Piece | What it is | Its one job here |
|---|---|---|
| **`soma23` skeleton** | A 23-body, 66-DOF humanoid MJCF that **ships inside the vendored ProtoMotions checkout** | The single rig the policy controls. Source of truth for joint count/order, limits, geometry, PD gains. |
| **BONES-SEED** | A 142k-clip mocap corpus authored *on* the SOMA skeleton | Supplies reference motion. Topology-matched to `soma23` by construction. |
| **NVIDIA SOMA Retargeter** | A cross-topology IK retargeter (SOMA → a differently-proportioned target) | **Contingency only.** Not used for MVP/V1. Reserved for the post-MVP morphology-variation layer (see §5.3). |
| **ProtoMotions** | The RL framework (PPO / AMP / ASE / MaskedMimic + the `MdpComponent` system) | Runs training, defines obs/reward/termination, exports ONNX. Used **pristine — zero vendor edits.** |
| **Genesis** | The physics simulator (`genesis-world==1.0.0`) | The real training and eval backend. Every physics gate runs here. |

**Why there is no retargeting stage for MVP:** `soma23` *is* the SOMA topology (a 77→23 subselection of `SOMASkeleton77`), so BONES-SEED clips are **subselected + coordinate-converted**, not retargeted. This is the exact property the retired Mixamo/Blender path lacked, and it removes the entire cross-skeleton error class (reflection, handedness, foot-slide) as a *supply* problem. (Evidence: `deep-dive-soma23.md` §1, `soma-stack-spike-design.md` §2, §8.)

---

## 3. End-to-end data flow

```mermaid
flowchart TD
    A["BONES-SEED clip<br/>(SOMASkeleton77, y-up)"] --> B["convert_soma23_*_to_proto.py<br/>subselect 77→23 · y-up→z-up<br/>re-FK on soma23 tree · contact labels"]
    B --> C["MotionLib .pt<br/>(the trainer's only motion input)"]
    C --> D{"Clip-admission gate<br/>(motion supply, §5)"}
    D -- "rejected" --> X["Fix / drop clip"]

    RIG["soma23 rig (MJCF)<br/>single source of truth"] --> OF{"Obs-faithfulness gate<br/>quaternion · DOF order · contacts"}

    subgraph pm ["ProtoMotions on Genesis (training + export)"]
      direction TB
      E["Stage C — Mimic<br/>stand → walk"] --> GL1{{"gate ladder + probe suite"}}
      GL1 --> F["Stage D — ASE<br/>frozen combat latent space"] --> GL2{{"gate ladder + probe suite"}}
      GL2 --> G["Stage E — MaskedMimic<br/>build + stat + style conditioned<br/>composition policy"] --> GL3{{"gate ladder + probe suite"}}
      GL3 --> H["Stage F — ONNX export<br/>single canonical DOF layout"]
    end

    D -- "admitted" --> E
    OF -- "pass" --> E
    H --> P{"ONNX / inference<br/>parity gate"}
    P --> I["→ game server (out of scope)"]

    subgraph ladder ["Two-bucket gate model (fail = hard stop)"]
      direction LR
      L1["pre-training:<br/>config-wired · obs-faithfulness ·<br/>clip-admission (data-correctness)"] --> L3["short probe run<br/>(post-training quality)"] --> L4["full run<br/>(post-training quality + visual)"]
    end

    GL1 -.->|"each checkpoint =" | ladder

    subgraph contingency [" "]
      direction LR
      R["SOMA Retargeter<br/>(post-MVP morphology only)"] -.-> B
    end
```

Everything up to and including the ONNX box is this document; the training + export stages all run in **ProtoMotions on Genesis**. Two gate shapes appear: **diamonds** (`{...}`) are suite gates — obs-faithfulness (rig), clip-admission (motion supply), and ONNX/inference parity (export); **hexagons** (`{{...}}`) are the **per-stage gate ladder** that every training stage must clear before the next begins. The bottom legend shows the **two-bucket gate model** (see §10): **pre-training** faithfulness gates (config-wired · obs-faithfulness · clip-admission data-correctness) → train → **post-training** gates (training-quality metrics + visual). The rig/pose/physics premise-checks that used to sit between were retired (audit `2026-07-12-stage1-gate-suite-audit.md`): the tracking-quality metric is the universal backstop — a bad rig/pose/physics shows up as bad tracking, so a separate physics premise-check is redundant. Every gate **runs on Genesis, asserts the backend, and eliminates failure rather than predicting success** — and clip-admission itself must first be made trustworthy (§5).

---

## 4. Stage A — Motion supply

**Goal:** turn raw BONES-SEED motion into a ProtoMotions `MotionLib` matched to `soma23`.

**Tool:** ProtoMotions' own converters — `convert_soma23_to_proto.py` (npy), `convert_soma23_bvh_to_proto.py` (raw BVH), `convert_soma23_npz_to_proto.py` (Kimodo output). All three do the same core steps (evidence: `deep-dive-bones-seed.md` §3):

1. **Subselect** 77 → 23 bodies (drop fingers, face, toe-ends).
2. **T-pose re-express** (BVH only) using the shipped standard T-pose offsets.
3. **Re-FK** on `soma23`'s *own* kinematic tree (not the 77-joint tree).
4. **y-up → z-up** coordinate convert (fixed, deterministic).
5. **Re-derive** DOF values + velocities from the corrected globals (`exp_map` decomposition).
6. **Contact labels** via a "low-and-slow" ground-contact heuristic.
7. **Quality filter** (floor penetration, velocity spikes, sustained-airborne rejection).

**Two things to know about the converter's output:**

- **Contact labels are ground-only**, not body-vs-body. A fighting game's *strike/hit* detection is a separate mechanism the project builds later (`knockout/protomotions_ext/` contact-match reward), not something the converter provides.
- **The airborne-duration filter can reject legitimate combat moves** (flying/jump kicks). Re-check that threshold before curating jump-heavy combat clips (`deep-dive-bones-seed.md` §3, step 7).

### 4.1 Combat-clip selection criteria

The dedicated "Martial Arts" category is small (**20 of 142,220**), but combat-relevant motion also lives in **adjacent categories** — e.g. boxing under "Sport" — so the working corpus is larger than the headline number suggests. **Clip curation is a manual, human-in-the-loop step:** the clips are hand-selected and provided at Phase 4, not auto-scraped. This section defines the criteria a candidate clip must meet to be accepted into the combat skill space (Stage D). Sourcing fallbacks, if curation still comes up short, are a paid expanded-corpus license or a **Kimodo** generative supplement (`deep-dive-kimodo.md` — its own license + VRAM caveats).

**Hard criteria (a clip is rejected if it fails any):**

1. **SOMA-native provenance.** The clip must be `SOMASkeleton77` (BONES-SEED or a SOMA-skeleton source), so ingestion stays a subselection, not a retarget (§4.2). Non-SOMA sources are out of scope for MVP.
2. **Passes clip-admission on Genesis** (§5), once the suite is recalibrated. No clip enters training on a visual eyeball alone.
3. **Single-actor.** One humanoid, no partner/opponent interaction baked into the mocap — the rig and sim are single-body; opponent contact is generated at fight time, not imitated.
4. **Licensable** under the resolved BONES-SEED tier (§12). A clip we cannot ship is not a candidate.
5. **Unarmed** (MVP). Weapon-handling clips are excluded from strike content; weapon-*idle/stance* clips may be admitted only as **posture/footwork** priors (below), never as attacks.
6. **Physically plausible on `soma23`** — no frames beyond the joint ceiling, no floor penetration, within the converter's quality filter. **Exception:** the airborne-duration filter can wrongly reject legitimate jump/flying kicks — for those, adjust the threshold deliberately rather than dropping the clip (`deep-dive-bones-seed.md` §3 step 7).

**Coverage criteria (the *set* must span these behaviors, not each clip):**

The target is ~12–18 clips (PRD §10.1) that, together, cover the combat vocabulary the composition policy will sequence:

- **Strikes** — the core: punches (jab/cross/hook/uppercut) and kicks. This is the content the corpus is thinnest on; prioritize it.
- **Guard / stance** — idle fighting posture and weight-shifting (boxing stance, weapon-idle stance clips qualify here).
- **Footwork** — steps, pivots, shuffles, distance management (advance/retreat), directly feeding the `footwork` stat dim (§8).
- **Defense** — blocks, slips, dodges, ducks.
- **Hit-reactions** — recoils/stagger from being struck (PRD §10.1 explicitly requires hit-reaction clips in MVP).

**Quality criteria (prefer, not require):**

- **Clean start/end pose** near a neutral stance, so clips compose without teleport artifacts.
- **Short, single-skill segments** (~1–4 s) rather than long combos — ASE builds a *primitive* latent space; combos emerge from composition, not from one clip.
- **Stylistic spread** across the aggressive/defensive/counter axis (§8 style bias), so the latent space has range to condition on.
- **Redundancy per behavior** — ≥2 examples of each core strike, so the latent space generalizes rather than memorizes one take.

**Anti-criteria (explicitly avoid):** cinematic/exaggerated "movie fight" motion that won't hold up physically; clips with sustained ground-lying/floor work (out of a stand-up fighter's vocabulary); prop-dependent motion whose meaning collapses without the prop.

### 4.2 The retargeter's real place

The SOMA Retargeter is **not on the MVP/V1 path** and is **not** how BONES-SEED reaches `soma23`. It does cross-topology IK + **proportion scaling** to a *differently-proportioned* target (its shipped example being Unitree G1 — a robot, not a game target). That capability maps onto exactly one future need: the **post-MVP morphology-variation layer** (PRD §10.3 — height/weight, weight classes, "rig scaling"). It enters the design only there, and even then it is **unproven for arbitrary targets** (its shipped output is a G1 CSV, not a ProtoMotions `MotionLib`), so rig scaling is the alternative. Using it for the uniform `soma23` MVP rig would re-introduce the very error class SOMA was adopted to remove (`soma-stack-spike-design.md` §8).

---

## 5. Stage B — Motion-supply validation (blocking recalibration workstream)

**Goal:** a clip-admission gate we can *trust* — one that admits good motion and rejects bad, verified against human eyes before it gates anything.

**Why this is its own stage, and why it blocks:** the SOMA-stack spike came back **NO-GO** (`soma-stack-spike-findings.md`), but an independent re-analysis of the raw result JSONs shows the NO-GO is **overwhelmingly a "suite not yet calibrated" verdict, not a "SOMA motion is unusable" verdict.** An untrustworthy gate is worse than no gate: it will silently reject good combat clips and stall Phase 4. So admission must be made trustworthy first.

### 5.1 What the failure analysis found

Comparing two runs that differ only in the clip (shipped BONES-SEED mini vs. a freshly-converted Kimodo clip), the failures sort into three buckets:

**Bucket 1 — suite calibration bugs (false rejections of legitimate motion; the majority):**

- **`left_right_sides_not_swapped` is miscalibrated.** Two independent clips report the *byte-identical* four mirrored pairs — statistically impossible if the clips were really swapped. Root cause is in the code: it compares against a **world-frame** average on a fixed **X (`lateral_axis=0`)**, and a yawed/walking character's left↔right separation lives on world **Y**. **Fix: compare in a heading-relative (root-yaw-removed) frame.**
- **`foot_slide` + `root_xy_within_foot_stance_hull` + `foot_up_axis_near_vertical` are one bug, not three.** All three gate on the converter's ground-contact labels. A reported foot-slide of 5.7 m/frame at 30 fps is 171 m/s — not a sliding planted foot but a **swing foot mislabeled as planted**. One bad contact label cascades into three red checks. **Fix: make the contact-label heuristic (or the checks' use of it) robust; validate labels against the visual oracle.**
- **`self_penetration_within_bound` is coarse-sphere conservatism.** Feet (`box` geoms) are approximated by their largest half-extent as a sphere radius, so a feet-together idle self-overlaps at the sphere level while the real boxes don't touch. **Fix: tighten foot geometry approximation / margins.**

**Bucket 2 — representation mismatch (the one scary-looking check, explained):**

- **`load_fidelity_to_reference`** failed on the shipped clip (max 2.36 rad) but was **exactly 0.0** on Kimodo — proving the replay harness is faithful. The shipped-clip error lands on `ForeArm_z`, at the ±π/gimbal boundary of the 3-orthogonal-hinge ball-joint approximation, where Genesis reads back an **equivalent-but-different hinge triple for the same orientation**. A `tol=0.01` raw-angle comparison reports a huge error for an *identical pose*. **Fix: compare in orientation space (quaternion geodesic distance), not raw DOF angles.**

**Bucket 3 — genuinely unresolved (not a code issue):**

- **Gate 1c — the real BONES-SEED provenance path — was never executed** (HuggingFace gated download returned 401). The shipped mini came from NVIDIA's *internal* pipeline; the raw-BVH path we would actually depend on is untested end-to-end.

The two checks that would catch true conversion/topology corruption (`bone_length_invariant`, `finite_motion_data`) **pass cleanly on both clips** — strong evidence the 77→23 mapping itself is sound.

### 5.2 The recalibration protocol (deliverables of this stage)

1. **Pick a known-good clip.** A simple locomotion clip, rendered via the **MuJoCo visual oracle**, eyeballed as correct by a human. This is the calibration ground truth (charts gate metrics; rendered video gates the visual).
2. **Fix the four issues** above, single-variable and attributed, each verified against the known-good clip: heading-relative handedness; contact-label robustness; orientation-space fidelity; coarse-sphere margins.
3. **Re-run the full suite** on the known-good clip until every check is green *for the right reason* (not by loosening thresholds until nothing fires — that would reintroduce a false-green failure mode; see `eval-gates-catalog.md`).
4. **Complete Gate 1c**: with a valid HuggingFace token, download one raw BONES-SEED BVH, run `convert_soma23_bvh_to_proto.py`, and admit it on Genesis.
5. **Only then** is admission promoted from advisory to a **blocking gate** on all downstream stages.

**Non-negotiable:** admission runs on **Genesis** and asserts the backend. A green replay on the wrong backend is not evidence (`training-execution-protocols.md` §1).

### 5.3 What "trustworthy" means

Admission **eliminates failure; it never predicts success.** A clean kinematic replay proves a clip *sits correctly on the rig*. It does **not** prove a fighting policy is trainable on it. The verdict must never overclaim.

---

## 6. Stage C — Foundation skills (Mimic: stand → walk)

**Goal:** a policy that tracks reference motion — first idle balance, then locomotion.

- **Stand** (PRD Phase 2): `Mimic` idle tracking from *perturbed* initial states (measure recovery margin, not clean-spawn survival).
- **Walk** (PRD Phase 3): velocity-conditioned locomotion with steering/path components. **No hand-built gait reward.**

**Recipe (fixed, not tuned):** use the ProtoMotions reference configs verbatim — `examples/experiments/mimic/mlp.py` (plain PPO Mimic) or `mlp_bm_l2c2.py` (the BeyondMimic σ-based, region-weighted, heading-invariant recipe — the successful tracking reference). Both are **pure PPO, no discriminator** (`deep-dive-protomotions.md` §4).

**Hard rule — no reward hand-tuning.** Imitation *is* the objective. Do not touch the mimic tracking coefficients (`gt/gr/gv/gav/rh`) as a performance lever, and do not add `alive`/uprightness/velocity shaping terms. A flat metric is a signal to diagnose the layer (physics → rig → obs → reward → optimizer), not to retune reward. Coefficients change only for *correctness* (realign to the reference, re-derive for the rig's length-scale, or fix a units bug), single-variable and attributed. To change reward *shape*, swap to the BeyondMimic recipe — never invent a term. (`CLAUDE.md` Technical non-negotiables.)

**Backend params:** train on Genesis at `soma23`'s actual Genesis simulation params (`fps=60, decimation=2, substeps=2` → 120 Hz physics, 60 Hz control). Do not cross-apply IsaacLab's `fps=120, decimation=4` numbers (`deep-dive-soma23.md` §6).

---

## 7. Stage D — Combat skill space (ASE)

**Goal:** a **frozen** low-level latent skill space over curated combat motion — the reusable motor primitives all fighters draw from.

- Build an **ASE latent skill space** over ~12–18 curated combat archetype + hit-reaction clips (PRD §10.1 Phase 4).
- Once built, the skill library is **frozen** — never retrained (PRD §7.3, glossary).
- ASE is adversarial-style (AMP/ASE discriminator) — a *different objective* from the mimic-tracking reference, used deliberately here for style/combat, not conflated with the pure-PPO Mimic layer (`CLAUDE.md`).

**Blocked on §4.1** (hand-selected combat clips meeting the selection criteria) and **§5** (a trustworthy admission gate, so curated combat clips are validated before they enter the latent space).

**Risk flag (PRD §12):** ASE on a single GPU at 66 DOF may be impractical. Pre-declare a cloud-GPU budget + trigger; descope combat if unaffordable.

---

## 8. Stage E — Build/stat-conditioned composition (MaskedMimic)

**Goal:** one policy — the fighter's "brain" — that sequences frozen skills, conditioned on the fighter's **build (body + stats)** and **coaching style**.

- **MaskedMimic** distills a build/stat-conditioned composition policy over the frozen ASE skill space (PRD §8).
- **Stat conditioning is first-class from the first Phase-4 run — it cannot be retrofitted** (PRD §12, a Critical risk). Lock the pipeline stat dims **before** Phase 4: **footwork, balance, speed, stamina** (mapping to game-facing Strength / Stamina / Agility). **Randomize stats per episode across the full range** and validate that behavior actually differentiates.
- **Style bias** (aggressive / defensive / counter) is implemented via **ASE latent unlock + task reward**, *not* hand-tuned reward weighting (PRD §10.1, §13).
- **Model B:** the policy is trained offline; in-game "training" increments a persistent stat vector the deployed policy reads. No per-user fine-tuning (PRD §11).

**Single conditioned policy = the core economic property:** adding a new fighter costs config + art, not training compute (PRD §8).

---

## 9. Stage F — Export & handoff (ONNX)

**Goal:** an ONNX policy the game server can step, faithful to what was trained.

- **One canonical layout end-to-end** (`env obs → policy → ONNX → inference`). Genesis's internal DOF order is permuted to the canonical `KinematicInfo` order **once, at the env boundary**; it never leaks into the policy or metrics (`deep-dive-genesis.md` §3).
- **Quaternion converted exactly once.** Raw Genesis entities are **wxyz**; ProtoMotions' public API is **xyzw**, converted once at the env boundary by `data_conversion`. Never read a position slice as a quaternion (`deep-dive-genesis.md` §2, `CLAUDE.md`).
- The `MdpComponent` system is what makes export faithful: one pure-tensor `compute_func` drives training, eval, render, and the exported ONNX (`deep-dive-protomotions.md` §3).

---

## 10. Gates — the full picture

Gates divide into **two buckets** by *when* they can run, and by *what* they protect (audit
`2026-07-12-stage1-gate-suite-audit.md`). The catalog of record is `docs/eval-gates-catalog.md`.

**Design principle — the tracking-quality metric is the universal backstop.** A bad rig, pose,
or physics manifests as bad motion-tracking, so the post-training tracking gate already catches
it. Separate rig/pose/physics *premise-checks* are therefore redundant and were **retired**. Only
gates that catch what the tracking metric *cannot self-detect* — a corrupt observation or a
corrupt clip — are additionally required (pre-training).

**Pre-training gates** (validate inputs/setup before spending training compute):

| Gate family | Protects | Runs when | Representative checks |
|---|---|---|---|
| **Obs-faithfulness** (`suites/obs_faithfulness.py`) | The env/rig wiring is correct before *any* training | Once per rig/env change | quaternion-converted-once (wxyz↔xyzw), DOF-channel order matches `KinematicInfo`, projected-gravity reflects forced tilt, post-reset contact non-zero, contact buffer common-ordered |
| **Clip-admission — data-correctness** (`suites/clip_admission.py`, §5) | Motion supply — the clip *data* is not corrupt | Per clip-set, before it enters training | finite motion data, bone-length invariant, load-fidelity (orientation-space), reference-contacts present, left/right handedness. *(Physics checks — self-penetration, foot-slide, stance-hull, sole-flatness, joint ceiling — retired: redundant to the tracking backstop.)* |
| **Config-wired** (`launch_stand_short_probe.py`) | The changed knob actually loaded | Every run | present in `resolved_configs.pt` (resume ignores `--overrides`) |

**Post-training gates** (require run metrics — answer "did the policy actually learn?"):

| Gate family | Protects | Runs when | Representative checks |
|---|---|---|---|
| **Training-quality metrics** *(evaluator not yet built — separate plan after run #1)* | The policy actually learned | Short probe + full run | motion-tracking error vs baseline, `explained_variance ≥ min`, `kl_max_per_dim ≤ cap`, `action_std` drift ≤ cap |
| **Visual gate** | The behavior is real, not a metric artifact | Full run (mandatory) | rendered rollout looks right — never substituted by a green metric |
| **Export parity** | The shipped policy equals the trained one | At ONNX export (Stage F) | ONNX/inference parity (outputs agree within tol), contact-match reward guard |

**Retired (audit 2026-07-12):** the Stage-1 zero-action rig probe suite and the stance/pose
premise-checks (reachability, stabilizability, sole-flatness, pose-sanity). Their *pitfall*
knowledge is retained in `eval-gates-catalog.md` in case a stance gate is ever rebuilt.

**The gate ladder** — a failed bucket is a hard stop with a recorded verdict, never worked
around silently (`training-execution-protocols.md`; `CLAUDE.md` rule 4):

```
pre-training (inputs faithful?)  →  train  →  post-training (did it learn? + does the video look right?)
```

**Rules that apply to all gates:**

- **Gates run on Genesis** (the real backend), and assert it. A green replay on the wrong backend is not evidence.
- **Gates eliminate failure; they do not predict success.** "Green" = "no obvious failure found," never "this will work."
- **Eliminate failure at the earliest, cheapest rung** — a defect caught at clip-replay never costs a full run.
- **Deterministic eval = the deployable policy** (the gate); stochastic drives training decisions. If deterministic degrades while stochastic looks healthy, stop and investigate (σ-creep / non-deployable).
- Every stage ends with a **`docs/run-ledger.md` row** citing real-backend evidence (`CLAUDE.md`).

---

## 11. Phasing (mapped to the PRD)

| PRD Phase | This doc | Blocked by | Exit signal |
|---|---|---|---|
| **0 — Spike** | Stages A + B foundations | — | Genesis kinematic replay + a **trustworthy** admission gate (§5) + Gate 1c complete |
| **1 — Foundation** | Stage A (rig port, clip ingestion) + Stage B (validation) | Phase 0 | Faithful eval + visual gate pass; no skill training yet |
| **2 — Stand** | Stage C (idle) | Phase 1 | Mimic idle tracking from perturbed init |
| **3 — Walk** | Stage C (locomotion) | Phase 2 | Velocity-conditioned locomotion, no hand-built gait reward |
| **4 — Combat** | Stages D + E | Phase 3 + §4.1 + §5 | ASE latent space + MaskedMimic composition, **stat conditioning validated** |
| **(export)** | Stage F | the trained stage being exported | ONNX matches the deterministic policy |

Combat in MVP ⇒ stat conditioning and hit-reaction clips are in MVP, **not deferrable** (PRD §10.1).

---

## 12. Risks & open decisions

| Risk / decision | Severity | Handling in this pipeline |
|---|---|---|
| **Admission gate not yet trustworthy** | High | §5 recalibration is blocking; validate against the visual oracle before it gates anything |
| **Combat-clip coverage** — strikes thin in "Martial Arts", but more exist in adjacent categories (e.g. boxing under "Sport") | Medium | §4.1 — hand-select against the selection criteria; strikes are the thin part, prioritize them; license / Kimodo-supplement only as fallback |
| **Phase 4 ASE impractical on single GPU** | Critical | Pre-declare cloud-GPU budget + trigger; descope combat if unaffordable (PRD §12) — candidate option below |
| **Stat-conditioning retrofit** | Critical | Lock stat dims before Phase 4; randomize per episode; validate differentiation (§8) |
| **BONES-SEED commercial-use tier** | High | **Open business decision** — confirm Academic / <$1M Qualifying Startup / paid tier before any BONES-SEED-derived asset ships. §6 carve-out permits RL-control-policy training regardless of tier (PRD §12) |
| **Genesis↔ProtoMotions maturity** | High | Genesis is community-contributed / upstream-badged "untested"; validate directly on Genesis; IsaacLab is the fallback (`deep-dive-genesis.md` §1) |
| **66-DOF training cost** | Medium | Size `num_envs`/batch for a higher-dimensional control problem; budget more wall-clock per phase (`deep-dive-soma23.md` §2) |
| **`soma23` has no anatomical joint limits** (uniform ±180°) | Medium | Anatomical sanity comes from imitation tracking + the admission ceiling check, not physics limits (`deep-dive-soma23.md` §3) |

**Open decisions carried from the spike** (`soma-stack-spike-findings.md`): BONES-SEED licensing tier; complete Gate 1c; whether other shipped-mini motion indices pass once the suite is recalibrated; whether to force-track `runs/` spike artifacts.

### 12.1 Cloud-GPU candidate: Hugging Face Jobs

For the Phase 4 cloud-GPU budget/trigger (PRD §12), **Hugging Face Jobs** (`hf jobs run` / `hf jobs uv run`) is a concrete, verified-pricing candidate — a pay-per-second Docker-image-based GPU rental service on HF's own infrastructure, distinct from HF's model/dataset hosting.

| Flavor | GPU mem | Hourly |
|---|---|---|
| T4 – small / medium | 16 GB | $0.40 / $0.60 |
| 1× L4 | 24 GB | $0.80 |
| A10G – large | 24 GB | $1.50 |
| **A100 – large** | 80 GB | **$2.50** |
| 4× A100 – large | 320 GB | $10.00 |
| H200 | 141 GB | $5.00 |

**Fits this pipeline's shape:** a Docker image + a long-running command is exactly what a ProtoMotions/Genesis training run is — no different in kind from any other cloud VM. Multi-GPU flavors (2×/4×/8× A100 or H200) are available if `num_envs` scaling needs more parallelism than one GPU offers.

**Two things to verify before committing a budget to it (not yet confirmed — treat as unproven, same discipline as any other gate):**

- **This project's WSL2-specific GPU fix (`LD_LIBRARY_PATH=/usr/lib/wsl/lib`) should not be needed** on a real Linux+NVIDIA-driver container — but that is an inference, not a verified fact on this specific service. Smoke-test with a short job that runs `gs.init(backend=gs.gpu)` before trusting it for a real run.
- **Maximum job duration is unconfirmed.** Jobs default to a 30-minute timeout (overridable), but no hard ceiling was found in the fetched docs. If Phase 4 needs multi-day training, either confirm a long-enough timeout exists or design the training loop to checkpoint-and-relaunch rather than assume one contiguous job.

**One constraint that changes how checkpointing must work:** Jobs storage is **ephemeral** — files are deleted when the job ends — so checkpoints/logs must be **pushed to the Hub (or another persistent store) during training**, not just once at the end. This needs to be built into the training loop's checkpoint callback.

**Unrelated to where training runs:** the headless-render (OSMesa) failure documented for this project's WSL2 setup is a code-level `AssertionError` inside Genesis's own vendored `pyrender` fork, not a WSL2-specific driver issue — it may reproduce on this service's containers too. The MuJoCo visual-oracle fallback (§10) would likely still be needed regardless of the training backend's location.

This is one candidate among others (AWS, Lambda Labs, RunPod, GCP); it is not yet a decision, only a priced, mechanism-checked option for whoever makes the final cloud-GPU budget call.

---

## 13. Summary

The pipeline is a straight line — **BONES-SEED → convert → validate → Mimic → ASE → MaskedMimic → ONNX** — on a single rig (`soma23`) and a single backend (Genesis), with **imitation, never reward tuning**, as the objective throughout. Two things are *not* solved and must not be treated as if they were: **combat-clip supply** (§4.1) and a **trustworthy admission gate** (§5). Everything downstream depends on closing those two, in that order, before Phase 4.
