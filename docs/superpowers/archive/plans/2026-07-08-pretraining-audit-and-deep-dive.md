# Pre-training audit and subsystem deep-dive

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Before any real training, audit the carried-over institutional knowledge (`README.md`, `CLAUDE.md`, `.claude/rules/*`, `docs/lessons-learned.md`, `docs/eval-gates-catalog.md`, the PRD, the spike spec) for correctness — trusting none of it at face value — and build hands-on, evidence-based understanding of SOMA/`soma23`, BONES-SEED, ProtoMotions, Genesis, and (exploratory) Kimodo-SOMA-SEED.

**Architecture:** Entirely within `knockout-lab-v2`, re-derived from fresh sources — a newly-cloned ProtoMotions checkout pinned at `b93d29c` plus public documentation — never from the prior `knockout-lab` / `knockout-lab-r7-reachability` worktrees, which hold outdated Mixamo-pipeline information. Each subsystem deep-dive and the audit table both produce a citable findings doc under `docs/superpowers/specs/`; the plan's exit artifact is corrected `README.md`/`CLAUDE.md`/rules, not just a findings report sitting next to unchanged docs.

**Tech Stack:** ProtoMotions (vendored, `git clone` + `pip install -e .`, no PyPI package), Genesis (`genesis-world==1.0.0`, plain pip dependency), `torch==2.5.0`, MuJoCo (`mujoco>=3.0`, FK oracle only), `huggingface_hub`/`pandas`/`pyarrow` (BONES-SEED metadata-only pull), WSL2 + `PYOPENGL_PLATFORM=osmesa` / `MUJOCO_GL=osmesa` headless render.

---

## Scope and ground rules

- **Workspace:** `knockout-lab-v2` only. The prior worktrees (`knockout-lab`, `knockout-lab-r7-reachability`) are **not** used as a source of facts, conclusions, or history for this work — per explicit instruction, they hold outdated/abandoned-pipeline information (the old Mixamo-rig campaign). Any technical fact needed about ProtoMotions/Genesis/SOMA is re-derived from a **fresh** clone of ProtoMotions into `knockout-lab-v2/third_party/` (pinned at `b93d29c`, per `CLAUDE.md`) plus public docs — not read from the old checkout.
- **Why cloning is required (resolved):** ProtoMotions has no PyPI package (confirmed against its own installation docs) — every backend (`Genesis`/`IsaacLab`/`Newton`/`MuJoCo`) is installed via `git clone` + `pip install -e .`. Genesis (`genesis-world==1.0.0`) *is* a normal PyPI dependency. So Genesis stays a plain pip install; ProtoMotions must be vendored, exactly as `README.md`/`CLAUDE.md` already specify. This isn't optional or a shortcut-able step.
- **Process discipline:** this plan is executed **one task at a time** via the `executing-plans` skill, with a written evidence map before any task is marked DONE (per `CLAUDE.md` "How to execute plans"). No background/parallel racing of tasks.
- **Output discipline:** every claim in the audit and every subsystem finding cites a concrete artifact — a file path + line, a command + output, or an external doc URL. No claim rests on memory or inference alone.
- **Trust nothing in `README.md` or `CLAUDE.md` at face value.** Both are treated as *claims to independently re-derive*, not sources of truth — every factual/technical statement in them (versions, pins, conventions, architecture descriptions) gets checked against a primary source (fresh ProtoMotions clone, Genesis's own docs, upstream vendor pages) before being trusted, kept, or corrected. Where a claim is stale or wrong, the doc gets rewritten as part of this plan, not just flagged.

## Out of scope (deliberately deferred)

- **Executing the SOMA-stack spike gate ladder** (Gate 1 Genesis kinematic replay, Gate 2 integration cost, Gate 3 data-fit verdict) — covered by a separate, dedicated plan. This plan stops at building verified understanding and a corrected documentation baseline; it does not produce a GO/NO-GO verdict on the SOMA stack itself or touch `docs/run-ledger.md`.
- Any rig/config authoring, `knockout/` package implementation, or training run.

---

### Task 1: Formalize this plan

**Files:**
- Create: `docs/superpowers/plans/2026-07-08-pretraining-audit-and-deep-dive.md` (this file)

- [x] **Step 1:** Write this plan document per repo convention (`docs/superpowers/plans/YYYY-MM-DD-<feature-name>.md`), transcribing the full approved scope so later tasks and any future reader have one canonical reference.

### Task 2: Environment setup (prerequisite for hands-on verification)

**Files:**
- Create: `.venv_wsl/` (venv, not tracked)
- Create: `third_party/ProtoMotions/` (fresh clone, pinned `b93d29c`)

- [x] **Step 1:** Create the venv, clone ProtoMotions fresh at `b93d29c` into `third_party/ProtoMotions/` (per `README.md` §Setup), install `requirements/genesis.txt`, install ProtoMotions editable, install this package + dev requirements. Confirm this alone brings in everything needed for the shipped SOMA/BONES-SEED assets — no separate SOMA-X repo or extra install is needed for `soma23_humanoid.xml`, the T-pose offset file (`data/soma/standard_t_pose_global_offsets_rots.p`), or the converter scripts; they ship inside the ProtoMotions checkout itself (confirm this holds at the fresh-clone pin, not assumed from prior research).
- [x] **Step 2:** Confirm GPU/CUDA availability on this machine (`nvidia-smi`, `torch.cuda.is_available()`) and record it — the prior campaign's compute assumption (single RTX 4060 Ti) is a fact to re-confirm, not assume, on this environment.
- [x] **Step 3:** Confirm headless render path (`PYOPENGL_PLATFORM=osmesa`, `MUJOCO_GL=osmesa`) works on this WSL2 setup.
- [x] **Step 4 (BONES-SEED-specific setup, checked live against the HuggingFace dataset page):**
  - `bones-studio/seed` is a **gated** HuggingFace dataset — even reading the metadata-only parquet requires an HF account and clicking through acceptance of the BONES-SEED License first (the same license this project must confirm its commercial-use tier against, per Task 3). This acceptance step is itself part of resolving the licensing-tier question, not a separate formality.
  - Install `huggingface_hub` (+ `pandas`/`pyarrow` to read `metadata/seed_metadata_v003.parquet`) — only needed for the metadata-only pull used in Task 7's combat-coverage quantification, not for the shipped mini `MotionLib` (which needs nothing extra, per Step 1).
  - **Explicit scope decision, don't default silently:** pull metadata-only (small, parquet + JSONL, sufficient to quantify martial-arts/combat clip coverage) — do **not** download the full corpus (`soma_uniform.tar.gz` et al., each capped under 50GB) for this audit/deep-dive plan. Full-corpus ingestion is a separate, later decision once the license tier and combat-coverage numbers are in hand.
  - No `git-lfs` needed if using the `huggingface_hub` Python API / CLI download path instead of `git clone`.

### Task 3: Audit institutional knowledge

**Files:**
- Read: `README.md`, `CLAUDE.md`, `.claude/rules/genesis-protomotions-practices.md`, `.claude/rules/training-execution-protocols.md`, `docs/lessons-learned.md`, `docs/eval-gates-catalog.md`, `docs/knockout-lab-prd.md`, `docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md`
- Create: `docs/superpowers/specs/2026-07-08-institutional-knowledge-audit.md`

- [x] **Step 1:** Read each of the following and extract every checkable factual/technical claim, then verify against a fresh authoritative source (the newly-cloned ProtoMotions tree, its official docs at nvlabs.github.io/ProtoMotions, or the relevant vendor page) — not against the old project's history, and not by trusting the doc's own prior wording:
  - `README.md` — tech-stack table, architecture diagram, setup instructions, pin justification.
  - `CLAUDE.md` — pinned commit, "pristine upstream / zero vendor edits" claim, technical non-negotiables (quaternion convention, DOF resolution, `resolved_configs.pt` behavior, reward/imitation rules).
  - `.claude/rules/genesis-protomotions-practices.md` — Genesis quaternion layering (`xyzw` vs `wxyz`), DOF indexing, MdpComponent purity, `in_keys` routing, PPO schedule warnings.
  - `.claude/rules/training-execution-protocols.md` — the probe suite, gate ladder stages.
  - `docs/lessons-learned.md` — confirm it's stated generically (no project-specific values leaked in) and that the physics/PPO claims are framework-agnostic and still correct.
  - `docs/eval-gates-catalog.md` — cross-check each gate's concept is still applicable to `soma23` (e.g. does soma23's rig have the same failure classes — tilted-sole risk, knee-axis risk — that motivated each gate?).
  - `docs/knockout-lab-prd.md` — technical assumptions in §8/§10/§12 (ProtoMotions+Genesis stack, phase gates, licensing risk framing).
  - `docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md` — this doc's Gate 0 claims ("already passed" based on inspection) were **never actually executed on Genesis** — flag this as an open item, not a settled fact, since `docs/run-ledger.md` still says "no runs yet." (Executing the gate ladder itself is out of scope — see "Out of scope" above.)
- [x] **Step 2:** Verify hands-on (not just from secondary research) each pre-identified lead:
  - **Likely-wrong claim, high severity:** `CLAUDE.md` ("Genesis is xyzw-native") and the spike spec both assert Genesis is natively xyzw. Public Genesis docs + ProtoMotions' own `GenesisSimulatorConfig` (`w_last=False`, documented as "wxyz (Genesis convention)") indicate the raw Genesis entity/qpos convention is **wxyz**; xyzw only appears after ProtoMotions' env-boundary conversion. `.claude/rules/genesis-protomotions-practices.md` already states it this (correct) way — `CLAUDE.md` and the spike spec look like the stale copies. Verify empirically (90°-yaw known-pose test on the fresh clone) before editing either doc — this empirical check is Task 5's Genesis deep-dive; cite its result here.
  - **Licensing framing gap:** the PRD (§12) and spike spec (Gate 3) treat BONES-SEED licensing as a to-be-confirmed detail. Public licensing terms (Bones Studio) describe a gated/proprietary license — commercial use auto-permitted only for academic users or startups under $1M revenue, otherwise requiring a paid license, with restrictions on training generative models that output substitutable motion data. This needs explicit legal-posture confirmation (which tier this project/company falls under) before any BONES-SEED-derived data ships in a commercial product, not just a "confirm before Phase 3" placeholder.
  - **Data-fit risk for a *fighting* game specifically:** public BONES-SEED metadata suggests martial-arts/combat content is a small slice of the corpus (locomotion/everyday/gesture-dominated). The spike's Gate 3 ("fight-relevant content catalogued") should be treated as a real risk to size, not a formality — worth quantifying against the ~12–18 combat clips the PRD's Phase 4 needs.
  - **Backend-maturity framing:** ProtoMotions upstream marks its own Genesis integration as experimental in its README/docs (vs. IsaacGym/IsaacLab, which is what its own SOMA/BONES demos use). Confirm this matches — and reinforces, rather than contradicts — this project's existing risk framing (`CLAUDE.md`/PRD already flag "Genesis↔ProtoMotions integration immaturity" as a High risk with IsaacLab as fallback).
  - **Minor labeling issue:** the pin `b93d29c` is described as "tag v3.1" in some docs; confirm whether it actually is a later, post-v3.1 commit. Low-severity, but worth correcting for precision.
  - **Pin freshness:** cross-reference with Task 8's pin-diff finding (`b93d29c` vs upstream `main`) — decide explicitly whether to bump or record why staying pinned is fine.
- [x] **Step 3:** Write `docs/superpowers/specs/2026-07-08-institutional-knowledge-audit.md` — a table of claim → verification method → verdict (confirmed / stale / incorrect / unverifiable-needs-decision) → fix (if any), including the leads above as starting entries (each still needs its own hands-on/source verification, not just secondary research, before being marked confirmed). Every "stale/incorrect" verdict feeds a concrete edit in Task 9 — the audit doesn't stop at a findings table.

### Task 4: Deep-dive — ProtoMotions framework

**Files:**
- Read: `third_party/ProtoMotions/protomotions/simulator/`, `third_party/ProtoMotions/protomotions/agents/` (or equivalent agent-hierarchy path), `third_party/ProtoMotions/examples/experiments/mimic/mlp.py`, `third_party/ProtoMotions/examples/experiments/mimic/mlp_bm_l2c2.py`
- Create: `docs/superpowers/specs/2026-07-08-deep-dive-protomotions.md`

- [x] **Step 1:** Inspect package layout, simulator abstraction (`protomotions/simulator/`), `MdpComponent` architecture (obs/reward/termination as pure tensor fns), `PPOAgentConfig`/agent hierarchy (`BaseAgent → PPO → AMP → ASE`, `Mimic`, `MaskedMimic`), robot registration mechanism.
- [x] **Step 2:** Read the Mimic/BeyondMimic reference experiment configs (`examples/experiments/mimic/mlp.py`, `mlp_bm_l2c2.py`) and record their actual reward coefficients verbatim (ground-truth for the "never hand-tune, only realign to reference" rule in `CLAUDE.md`).
- [x] **Step 3:** Write findings to `docs/superpowers/specs/2026-07-08-deep-dive-protomotions.md`, each finding citing file path + line from the fresh clone.

### Task 5: Deep-dive — Genesis backend

**Files:**
- Read: `third_party/ProtoMotions/protomotions/simulator/genesis/`
- Create: `docs/superpowers/specs/2026-07-08-deep-dive-genesis.md`

- [x] **Step 1:** Record Genesis version/maturity from the installed package and upstream docs.
- [x] **Step 2:** Empirically verify the quaternion convention with a 90°-yaw known-pose test on the fresh clone (not assumed from docs) — this is the authoritative check feeding Task 3 Step 2's xyzw/wxyz lead.
- [x] **Step 3:** Record DOF-ordering behavior, offscreen render support on this machine, and relationship to `torch==2.5.0`.
- [x] **Step 4:** Write findings to `docs/superpowers/specs/2026-07-08-deep-dive-genesis.md`.

### Task 6: Deep-dive — SOMA / `soma23` rig

**Files:**
- Read: `third_party/ProtoMotions/protomotions/data/assets/mjcf/soma23_humanoid.xml`, `third_party/ProtoMotions/protomotions/robot_configs/soma23.py` (or equivalent)
- Create: `docs/superpowers/specs/2026-07-08-deep-dive-soma23.md`

- [x] **Step 1:** Inspect the shipped `soma23_humanoid.xml` and `Soma23RobotConfig` in the fresh clone: body/joint/actuator counts, PD gains (generic vs tuned), joint limits, collision geometry.
- [x] **Step 2:** Resolve the SOMA skeleton-variant question directly from source — is `soma23` derived from a 30-joint or 77-joint SOMA variant, and does that match how BONES-SEED clips are shipped?
- [x] **Step 3:** Write findings to `docs/superpowers/specs/2026-07-08-deep-dive-soma23.md`.

### Task 7: Deep-dive — BONES-SEED corpus

**Files:**
- Read: `third_party/ProtoMotions/data/scripts/convert_soma23_to_proto.py` (and `_bvh_to_proto.py`), BONES-SEED metadata parquet (via `huggingface_hub`)
- Create: `docs/superpowers/specs/2026-07-08-deep-dive-bones-seed.md`

- [x] **Step 1:** Locate the shipped mini `MotionLib`, review `convert_soma23_to_proto.py` / `convert_soma23_bvh_to_proto.py` mechanics (subselection + y-up→z-up, T-pose re-expression, contact-label derivation, motion filters).
- [x] **Step 2:** Confirm directly against Bones Studio's published license terms which commercial-use tier this project falls under (academic / qualifying-startup-under-$1M / needs-a-paid-license) — accepting the HF gated-access terms (Task 2 Step 4) is part of this.
- [x] **Step 3:** Using the metadata-only parquet pull (Task 2 Step 4), quantify combat/martial-arts clip coverage against the PRD's ~12–18-clip Phase 4 need (public category breakdown already shows a **"Martial Arts" category at only 20 motions** out of 142,220 — confirm this from the actual metadata file rather than the category label alone, since combat-relevant motion may also hide under "Sport"/"Stunts"/"Gaming").
- [x] **Step 4:** Write findings to `docs/superpowers/specs/2026-07-08-deep-dive-bones-seed.md`.

### Task 8: Pin freshness check

**Files:**
- Read: `third_party/ProtoMotions/` git log (fresh clone vs upstream `main`)
- Modify: `CLAUDE.md` (pin declaration, in Task 9)

- [x] **Step 1:** Diff the `b93d29c` pin against upstream `main`; enumerate the intervening commits.
- [x] **Step 2:** Decide explicitly: bump the pin past `d85bc21` ("Fix MJCF NumPy scalar control parsing", touches `protomotions/components/pose_lib.py`, the MJCF/`KinematicInfo` parsing path `soma23_humanoid.xml` goes through), or record why staying on `b93d29c` is fine (e.g. fix doesn't affect `soma23`'s specific MJCF attributes) — don't leave it unexamined.
- [x] **Step 3:** Record the decision with reasoning; feeds Task 9's `CLAUDE.md` update.

### Task 9: Exploratory deep-dive — Kimodo-SOMA-SEED

**Files:**
- Read: `third_party/ProtoMotions/data/soma-kimodo-generated/`, `third_party/ProtoMotions/data/scripts/convert_soma23_npz_to_proto.py`
- Create: `docs/superpowers/specs/2026-07-08-deep-dive-kimodo.md`

- [x] **Step 1:** Confirm the shipped Kimodo-generated example pipeline (`data/soma-kimodo-generated/` + `convert_soma23_npz_to_proto.py`, already inside the ProtoMotions checkout per Task 2 Step 1) works with zero extra setup.
- [x] **Step 2:** Without running it, record what actually running Kimodo generation would additionally require: separate repo clone (`nv-tlabs/kimodo`), GPU, model checkpoint download, and its license terms — distinct from and layered on top of the BONES-SEED license since the `Kimodo-SOMA-SEED` checkpoint variant is trained on BONES-SEED. Note its tech report states its (broader, private) training data includes "actions and combat" — a plausible future lever if BONES-SEED's public combat coverage (Task 7) proves too thin for Phase 4.
- [x] **Step 3:** Write findings to `docs/superpowers/specs/2026-07-08-deep-dive-kimodo.md`. No BONES-SEED-full-corpus or Kimodo-repo setup is triggered by this task.

### Task 10: Update docs (synthesis and exit)

**Files:**
- Modify: `README.md`, `CLAUDE.md`, `.claude/rules/genesis-protomotions-practices.md` (if needed), any other rule file the audit flagged

- [x] **Step 1:** Consolidate Task 3's audit table (already written to `docs/superpowers/specs/2026-07-08-institutional-knowledge-audit.md`).
- [x] **Step 2:** Rewrite `README.md` and `CLAUDE.md` (and any rule file, e.g. `.claude/rules/genesis-protomotions-practices.md` if the quaternion-convention wording needs tightening) wherever the audit found a stale or incorrect claim — each edit cites the fresh evidence that justified it (file/line in the clone, command output, or external doc URL).
- [x] **Step 3:** Record the pin-freshness decision (Task 8) in `CLAUDE.md`'s pin declaration.
- [x] **Step 4:** Verify the explicit exit criterion: `README.md`/`CLAUDE.md`/rules contain no claim that contradicts a primary source checked during this plan, and the audit doc + five subsystem deep-dive docs (ProtoMotions, Genesis, soma23, BONES-SEED, Kimodo-SOMA-SEED) exist as the evidence trail — before the follow-on spike-execution plan begins.

---

## Self-review notes

- **Spec coverage:** every Track A/B/C item from the approved plan maps to a task above (Track A → Task 3, Track B → Task 2, Track C items 1–5 → Tasks 4–7 and 9, pin-freshness lead → Task 8, synthesis → Task 10).
- **Out-of-scope carried forward verbatim:** executing the spike gate ladder itself remains excluded — a separate plan.
- **Deliverables:** one dated findings doc per deep-dive/audit task under `docs/superpowers/specs/`, plus corrected `README.md`/`CLAUDE.md`/rules as the final exit artifact.

**Completion note (2026-07-08):** All tasks confirmed done via the evidence map in `docs/superpowers/plans/2026-07-08-institutional-knowledge-audit-fixes.md` Task 4. The four residual gaps that evidence map surfaced (a stale date transposition and three under-specified risk write-ups) were closed by that same follow-on plan's Tasks 1–3.
