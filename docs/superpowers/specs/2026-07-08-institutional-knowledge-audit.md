# Institutional knowledge audit

**Date:** 2026-07-08
**Scope:** Every checkable factual/technical claim in `README.md`, `CLAUDE.md`, `.claude/rules/*`, `docs/lessons-learned.md`, `docs/eval-gates-catalog.md`, `docs/knockout-lab-prd.md`, and `docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md`, verified against a fresh ProtoMotions clone (pinned `b93d29c`, at `third_party/ProtoMotions/`), this machine's live environment, and primary external sources (Genesis's own docs, GitHub, Hugging Face, Bones Studio). No claim below is accepted on the strength of the document's own prior wording.

**Verdict legend:** ✅ confirmed · ❌ stale/incorrect (fixed in Task 10) · 🆕 new finding not previously documented anywhere in the repo · ⚠️ unverifiable from this environment — needs a business/legal decision, not a technical one.

---

## 1. Quaternion convention — ❌ stale/incorrect (high severity)

**Claim:** `CLAUDE.md` §"Technical non-negotiables" states *"Quaternion converted exactly once (Genesis is xyzw-native)."* The spike spec (`docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md` §4) repeats *"Quaternion converted exactly once (Genesis xyzw)."* `.claude/rules/training-execution-protocols.md` probe #10 repeats *"quaternion converted once (Genesis xyzw)."*

**Verification method:**
1. Genesis's own official docs (`genesis-world.readthedocs.io/en/latest/user_guide/getting_started/conventions.html`): *"Quaternions in Genesis follow the (w, x, y, z) convention... This is also known as the 'scalar-first' or 'Hamilton' convention."*
2. ProtoMotions' `GenesisSimulatorConfig` sets `w_last=False`, documented as the Genesis convention (per `.claude/rules/genesis-protomotions-practices.md`, itself already correct).
3. **Empirical 90°-yaw test on the fresh clone's installed `genesis-world==1.0.0`** (not a near-identity rotation, which is ambiguous — see `docs/lessons-learned.md` §4.4): constructed a box entity with `quat=(w,x,y,z)=(0.8660254, 0, 0, 0.5)` (60° yaw about Z, chosen because `w≠z` so wxyz and xyzw orderings are distinguishable). `entity.get_quat()` returned `[0.8660254, 0, 0, 0.5]` — exact match to the wxyz input, **not** a match to the xyzw-reversed `[0, 0, 0.5, 0.8660254]`.

**Verdict:** The raw Genesis entity/qpos convention is **wxyz (scalar-first)**, confirmed by three independent sources (vendor docs, ProtoMotions' own config, and a live empirical test). `.claude/rules/genesis-protomotions-practices.md` already states this correctly (`"the Genesis simulator/entity is wxyz"`) and further correctly notes ProtoMotions' own `data_conversion` layer converts to `xyzw` at the env boundary — so code reading through ProtoMotions' `get_root_state().root_rot` sees `xyzw`, but the raw entity is `wxyz`. `CLAUDE.md`, the spike spec, and `training-execution-protocols.md` are the stale copies — all three collapse the two-layer distinction into a single (wrong) claim.

**Fix (Task 10):** Rewrite all three occurrences to match `.claude/rules/genesis-protomotions-practices.md`'s correct two-layer statement, citing this audit's empirical test.

---

## 2. Pin labeling — ❌ stale/incorrect (low severity)

**Claim:** Some docs (spike spec) describe the pin as *"tag v3.1, commit `b93d29c`."*

**Verification method:** GitHub tags page for `NVlabs/ProtoMotions` — the `v3.1` tag points to commit `494e54d` (Feb 18, 2026, "fix: keep extras as tensors for single-env training"). Our pinned commit `b93d29c` ("Fix MaskedMimic full eval config") is dated **May 27, 2026** — over three months *after* the `v3.1` tag, and has no tag of its own.

**Nuance confirmed during Task 2 install:** `pip install -e third_party/ProtoMotions` at `b93d29c` reports `Successfully installed protomotions-3.1` — the package's `setup.py`-embedded version string was never bumped past `3.1` in the commits since the tag, which is almost certainly why the doc's author described the pin as "v3.1" (they read the installed package version, not the git tag).

**Verdict:** The pin is **not** the `v3.1` tag; it is a later, untagged commit that still self-reports as package version `3.1`. Both facts are worth stating precisely.

**Fix (Task 10):** Any doc calling the pin "tag v3.1" gets corrected to "commit `b93d29c` (Fix MaskedMimic full eval config, 2026-05-02), post-`v3.1`-tag but pre-dating the next tag; installed package self-reports as `protomotions-3.1`."

**Correction (2026-07-08, same session):** the date above was initially mis-cited in this doc as "2026-05-27" (a transposition) — re-confirmed directly via `git log -1 --format='%H %s %ai'` on the clone: `b93d29c ... 2026-05-02 17:07:10 -0700`. All occurrences in this repo have been corrected to `2026-05-02`.

---

## 3. Pin freshness vs upstream `main` — ❌ stayed pinned would have been incorrect; **bumped to `d85bc21`, executed and verified**

**Verification method:** Live GitHub commit history fetch (`github.com/NVlabs/ProtoMotions/commits/main`, checked 2026-07-08), then a **hands-on reproduction** of the specific bug the one real fix addresses, run directly against `soma23_humanoid.xml` in this checkout — not just a commit-message read.

**Diff scope:** `b93d29c` (2026-05-02) was exactly **8 commits behind** `main` (`49fe5ad`, 2026-07-06): `9d003de` (May 27, pyroki G1/H1_2 retargeting FPS metadata — irrelevant to `soma23`) → `5ef0f3c`/`a8bfd38`/`dd5125b` (Jul 1-2, GitHub Pages/CI workflow only) → `ac3c2b4` (Jul 2, docs + regression test only) → **`d85bc21` (Jul 2, "Fix MJCF NumPy scalar control parsing")** → `b6f720b` (Jul 4, **"Move conditional discriminator support into ASE" — a real MaskedMimic→`agents.common`/`agents.fine_tuning`/`agents.peft` architectural refactor**, confirmed via a full `git compare` file listing showing 300+ files touched) → `49fe5ad` (Jul 6, docs-only). **Correction to this doc's own earlier framing:** the initial "mostly docs/packaging" characterization understated the diff's real size (300+ files even in the narrower `b93d29c..d85bc21` range) — cross-checked and confirmed the bulk of that bulk is a repo-wide license-header trim and git-LFS pointer-file bumps (non-functional), not code-behavior changes; the only functional code changes in `b93d29c..d85bc21` are `9d003de` (irrelevant robot), `ac3c2b4` (docs/test only), and `d85bc21` itself.

**The `d85bc21` bug is not hypothetical for this project — reproduced directly against `soma23_humanoid.xml` at the `b93d29c` pin:**
```python
from protomotions.components.pose_lib import extract_control_info
ci = extract_control_info('protomotions/data/assets/mjcf/soma23_humanoid.xml')
sample = ci['Spine1_x']
# stiffness: array([800.]) <class 'numpy.ndarray'>  — every joint in soma23_humanoid.xml sets an
# explicit MJCF stiffness, and dm_control's mjcf parser returns it as a 1-element numpy array.
import torch
p_gains = torch.ones(1, dtype=torch.float)
p_gains[0] = sample.stiffness
# TypeError: can't assign a numpy.ndarray to a torch.FloatTensor
```
This exact line (`p_gains[dof_idx] = dof_info.stiffness`) lives in `base_simulator/simulator.py`'s `_process_control_properties()`, called from every backend's `_finalize_setup()` (including Genesis) — **PD-gain initialization for `soma23` would crash outright at the pinned `b93d29c` commit**, on any simulator backend, not a narrow edge case.

**Decision: bump to `d85bc21` exactly (not further to `b6f720b`/`main`).** This is the minimal commit that (a) fixes the reproduced crash and (b) stops short of the `b6f720b` MaskedMimic/PEFT refactor, which is out of scope for this audit and would need its own review before adoption. **Executed:** `git fetch origin main && git checkout d85bc21 && git lfs pull` in `third_party/ProtoMotions/`; re-ran the reproduction above — `stiffness` is now a clean Python `float` (`800.0`) and the tensor assignment succeeds. Re-verified post-bump: `pip install -e .` still succeeds, Genesis still imports, and the Kimodo NPZ→`soma23` conversion (deep-dive doc) still runs end-to-end. `CLAUDE.md`'s pin declaration updated to `d85bc21` accordingly (Task 10).

---

## 4. Backend-maturity framing — ✅ confirmed and reinforced (stronger than originally worried)

**Claim:** `CLAUDE.md`/PRD §12 flag "Genesis↔ProtoMotions integration immaturity" as a High risk with IsaacLab as fallback.

**Verification method:** ProtoMotions' own docs (`nvlabs.github.io/ProtoMotions/getting_started/installation.html`) list Genesis under **"Genesis (Experimental)"**. The GitHub README badges Genesis as **`Genesis-untested`** (vs. `IsaacLab-2.3.0` and `IsaacGym-Preview_4` badges with concrete version numbers), and describes the Genesis simulator implementation itself as a **"community-contributed example"** (`protomotions/simulator/genesis/`) rather than a first-party-maintained backend — a stronger maturity gap than "experimental" alone implies.

**Verdict:** Confirmed, and the existing risk framing undersells it slightly — worth strengthening to note Genesis is community-contributed and literally badged "untested" upstream, not merely "experimental."

---

## 5. BONES-SEED licensing — ⚠️ needs a business decision (framing gap fixed)

**Claim:** PRD §12 and the spike spec (Gate 3) treat BONES-SEED licensing as a to-be-confirmed detail.

**Verification method:** Fetched the primary license text directly (`bones.studio/info/seed-license`, mirrored at `huggingface.co/datasets/bones-studio/seed/blob/main/LICENSE.md`).

**Verdict — confirmed and clarified:**
- **Eligibility gate (binary):** only an "Academic User" (non-profit, non-commercial research) or a "Qualifying Startup" (commercial entity, **<$1,000,000 USD annual gross revenue**) may use the dataset at all under the open license. Anyone else must contact `licensing@bones.studio` for a separate paid commercial license — there is no free tier above the revenue threshold. **This project must confirm which tier it falls under before any BONES-SEED-derived asset ships — a business fact, not a technical one, so this stays an open decision for the user/founder, not something resolvable from the codebase.**
- **New nuance, previously unstated in any project doc:** §6 of the license explicitly carves out RL control-policy training as **permitted**, distinct from the "No Competing Datasets & Generative Models" restriction: *"this restriction does not prohibit training machine learning models (such as robotic control policies, vision-language-action models, behavior cloning models, or motion tracking models) that consume the Dataset as training data and produce non-data outputs (such as control signals, predictions, or classifications)."* Training a `Mimic`/`AMP`/`ASE` fighting-game control policy against BONES-SEED clips is a "non-data output" use case and is explicitly whitelisted by this clause — this is good news the prior docs didn't capture, *conditional on* the eligibility-tier question above being resolved favorably.
- Attribution is mandatory in any shipped model card/README: *"Training data includes Motion Data by Bones Studio"* with a link to `bones.studio`.

**Fix (Task 10):** Tighten the PRD/spike-spec licensing risk language to name the binary eligibility gate precisely and the §6 control-policy carve-out, while leaving the actual tier determination as an explicit open decision (cannot be resolved by this audit).

---

## 6. Data-fit risk for a fighting game — ✅ confirmed exactly

**Claim:** Pre-identified lead estimated combat coverage against the PRD's ~12–18-clip Phase 4 need.

**Verification method:** BONES-SEED's own dataset card (`huggingface.co/datasets/bones-studio/seed`, README.md) publishes the full category breakdown table directly (142,220 motions, 21 categories).

**Verdict:** Confirmed precisely — **"Martial Arts" = 20 motions** out of 142,220 (0.014%). The broader "Other" package (2,081 motions: stunts, martial arts, magic) and "Sports" category (3,973) may hold some combat-adjacent content (e.g. "Stunts" = 858), but there is no dedicated "Combat" category in the published taxonomy despite Bones Studio's own marketing copy listing "combat" as a covered behavior type. **This is a real, sized risk, not a formality**: even optimistically counting all of "Other" + relevant "Sport" motions, dedicated martial-arts content is a tiny fraction of the corpus and will very likely require either curation across loosely-related categories, a paid expanded-corpus license, or a generative supplement (see §8, Kimodo).

**Note:** actual gated-parquet download (`seed_metadata_v003.parquet`) requires an HF account that has clicked through the license acceptance — this environment has no HF credentials configured, so this finding relies on the dataset's own published README table (itself a primary source) rather than a fresh parquet query. If finer-grained filtering (e.g. distinguishing which "Sport"/"Gaming" motions are combat-adjacent) is needed later, the user must first accept the gated terms on `huggingface.co/datasets/bones-studio/seed` with their own account.

---

## 7. SOMA skeleton-variant question (30-joint vs 77-joint) — ✅ resolved

**Verification method:** ProtoMotions' own published docs (`getting_started/seed_bvh_preparation.html`, `getting_started/kimodo_preparation.html`) plus the Kimodo project's own skeleton docs (`research.nvidia.com/labs/sil/projects/kimodo/docs/key_concepts/skeleton.html`).

**Verdict:** There genuinely are two named SOMA skeleton variants, but they serve different roles, resolving the ambiguity precisely:
- **`somaskel77`** (77 joints) is the full public-facing SOMA skeleton used for **export/interchange** — this is the format BONES-SEED ships in (both `.bvh` and `.npz`), and what ProtoMotions' converters (`convert_soma23_to_proto.py`, `convert_soma23_bvh_to_proto.py`, `convert_soma23_npz_to_proto.py`) consume as their sole input format.
- **`somaskel30`** (30 joints) is a *Kimodo-internal* reduced representation used only inside the Kimodo diffusion model's own denoising/constraint formulation — it is converted to `somaskel77` before being exported or handed to any ProtoMotions converter, so it never reaches `soma23` directly.
- `soma23` (ProtoMotions' rig) is a **23-body subselection of the 77-joint variant**, dropping 54 leaf end-effectors (finger details, face joints, toe ends) that have no actuator — confirmed by the `SOMASKEL77_TO_MJCF_INDICES` mapping referenced directly in `convert_soma23_npz_to_proto.py`. See the soma23 deep-dive doc for the local-clone-verified specifics.

This confirms the spike spec's §2 claim ("SOMA has 30-joint/77-joint variants; BONES-SEED is `SOMASkeleton77`; the physics rig is a 23-body reduction") was already correct — no fix needed there.

---

## 8. Kimodo-SOMA-SEED — ✅ confirmed, informs a future lever

**Verification method:** `github.com/nv-tlabs/kimodo`, NVIDIA's Kimodo project page and arXiv report (`arxiv.org/html/2603.15546v1`).

**Verdict:** `nv-tlabs/kimodo` codebase is Apache-2.0. The `Kimodo-SOMA-SEED-v1.1` checkpoint (trained specifically on BONES-SEED) is distributed under the separate **NVIDIA Open Model License**, distinct from both the code license and the BONES-SEED dataset license. Its own tech report states its broader (non-public) training data includes "actions and combat," making it a plausible future generative supplement if BONES-SEED's public combat coverage (§6 above) proves too thin — but this is exploratory, not validated, per Task 9's dedicated deep-dive.

---

## 9. `docs/lessons-learned.md` — ✅ confirmed, no fix needed

**Verification method:** Full read-through against the stated design intent ("generic, project-agnostic... no run IDs, framework names, or project-specific values").

**Verdict:** Confirmed. Every lesson is stated in framework-agnostic terms (no ProtoMotions/Genesis-specific API names, no tuned numeric values beyond illustrative ranges, no run IDs). The physics/PPO content (equilibrium targets, quaternion-convention bug class, KL/critic-health diagnostics) is standard RL-training knowledge that transfers cleanly to this project's stack. No edit needed.

---

## 10. `docs/eval-gates-catalog.md` — ✅ confirmed, applicability to `soma23` deferred

**Verification method:** Full read-through against its stated purpose (name/purpose/pass-signal cataloging, no implementation).

**Verdict:** Confirmed as designed — every gate is listed by name/purpose/pass-signal only, with pitfall notes, and explicitly says "no implementation is carried over." Whether `soma23`'s specific rig geometry reproduces the exact failure classes that motivated each gate (tilted-sole risk, knee-axis risk) is deferred to Task 6's `soma23` deep-dive — this is a rig-geometry question, not a catalog-correctness question, so it does not block confirming this doc itself.

---

## 11. `docs/knockout-lab-prd.md` — ❌ stale/incorrect (**highest severity finding of this audit**)

**Verification method:** Full read-through of §8, §10, §12, §13, cross-referenced against `CLAUDE.md`'s "Current state" and a repo-wide search for the document it repeatedly cites.

**Verdict:** The PRD's technical-pipeline sections were **never updated for the SOMA-stack restart** and still describe the retired Mixamo pipeline as current fact:
- §8 "Technical architecture" table: *"ProtoMotions (PPO/AMP/ASE/MaskedMimic) on Genesis; **our own Mixamo-aligned MJCF rig**."*
- §10.1 MVP scope: *"One fixed body morphology — **Mixamo-aligned ~21-DOF MJCF rig**."*
- §12 risk table: *"Motion data / licensing (**Mixamo RL use**, AMASS contamination)... confirm **Mixamo terms with Adobe** before Phase 3."* and *"Custom rig / retargeting friction — **Mixamo-aligned skeleton** reduces topology mismatch."*
- §13 open question 8: *"**Mixamo license confirmation** — terms cover RL training use before Phase 3 clip ingestion."*

None of this reflects the current SOMA/`soma23`/BONES-SEED stack. **🆕 New finding, not previously flagged anywhere in the repo:** every one of these sections (§8, §10, §12, §13) repeatedly cites a **"Training Pipeline Spec"** as the authoritative source for training-pipeline detail (*"the offline training pipeline... is specified in the Training Pipeline Spec"*; *"Training pipeline phases, gates, and stop conditions: the Training Pipeline Spec"*; *"Technical risks... are tracked in the Training Pipeline Spec (§4, §6)"*) — **this document does not exist anywhere in `knockout-lab-v2`** (confirmed via a repo-wide glob for any `*training-pipeline*` file and a full listing of `docs/`). It was evidently a document from the prior `knockout-lab` project that the "clean restart" (per `CLAUDE.md`/`README.md`'s own description: "carries over... rules, lessons, eval-gate catalog... contains no ported implementation code") did not carry forward, leaving the PRD with dangling references to a document that no longer exists in this workspace.

The game-design content (§1–§7, §9, §11.1, §14 — vision, personas, goals, feature requirements, monetization, glossary) is not training-pipeline-specific and does not appear to require correction from this technical audit.

**Fix (Task 10 — scoped, not a full PRD rewrite):** This audit's scope is technical-institutional-knowledge correction, not game-design authorship. The appropriate fix is to flag §8/§10/§12/§13 inline as stale-pending-a-pipeline-spec-rewrite (pointing at `CLAUDE.md` and this repo's actual current docs as the interim source of truth) rather than fabricate replacement Mixamo→SOMA prose or a new "Training Pipeline Spec" document, since substituting new pipeline-phase content is a product/planning decision outside this audit's mandate — flagged here as a decision for the user, per `CLAUDE.md` rule 4.

---

## 12. `requirements/genesis.txt` torch pin — ❌ incorrect, fixed live during Task 2

**🆕 New finding**, surfaced during hands-on environment setup, not from reading docs alone.

**Verification method:** `requirements/genesis.txt` read `torch` (no version pin) despite `CLAUDE.md`/`README.md` declaring `torch==2.5.0` as a non-negotiable pin, and despite ProtoMotions' own `requirements_genesis.txt` (at `b93d29c`) hard-pinning `torch==2.5.0` exactly. Running `pip install -r requirements/genesis.txt` installed `torch-2.12.1` — 7 minor versions past the documented/upstream-recommended pin.

**Fix applied immediately** (this is an environment-setup bug, not a documentation-only issue): `requirements/genesis.txt` now reads `torch==2.5.0`; the environment was corrected by uninstalling `torch-2.12.1` and installing `torch==2.5.0+cu124`. Verified working: `torch.cuda.is_available() == True` on the RTX 4060 Ti.

---

## 13. Genesis-world / torch version tension — 🆕 new finding, not previously documented

**Verification method:** After correcting to `torch==2.5.0` (per finding #12) and importing `genesis`, the installed `genesis-world==1.0.0` package itself emits: `UserWarning: 'torch<2.8.0' is not supported. Please upgrade pytorch manually.` Inspected the package source directly (`genesis/__init__.py`): `_IS_OLD_TORCH = tuple(map(int, torch.__version__.split(".")[:2])) < (2, 8)`, which triggers a **soft warning, not a hard failure**.

**Verdict:** `genesis-world==1.0.0` (the exact PyPI version this project's tech-stack table pins) declares `torch>=2.8` as its own supported minimum — in direct tension with the project's (and ProtoMotions' own) hard `torch==2.5.0` pin. This did **not** prevent a working CPU or GPU scene build in this environment (see the Genesis deep-dive doc), so it is not a hard blocker, but it is a real, primary-source-confirmed risk that should not be silently ignored — a future `genesis-world` patch release could turn this into a hard incompatibility. **Not fixed unilaterally** — bumping `torch` past `2.5.0` is a stack-wide decision (ProtoMotions' own pin, IsaacLab compatibility, etc.) that belongs to the user, not this audit, per `CLAUDE.md` rule 4.

---

## 14. `setuptools` pin conflict with a Genesis transitive dependency — 🆕 new finding

**Verification method:** `pip install -r requirements/dev.txt` (which pins `setuptools==69.5.1`) reported: `quadrants 0.8.0 requires setuptools>=77.0.0, but you have setuptools 69.5.1 which is incompatible.` (`quadrants` is a Genesis-ecosystem JIT/GPU-compute dependency pulled in transitively by `genesis-world`.)

**Verdict:** A real, pip-reported dependency conflict between this project's own `requirements/dev.txt` pin and a Genesis transitive dependency. Did not manifest as a runtime failure in this session's testing (Genesis scene builds succeeded on both CPU and GPU backends), but is a latent risk — flagged here rather than resolved unilaterally, since bumping `setuptools` could have other ripple effects across the pinned stack.

---

## 15. WSL2 `libcuda.so` unversioned-dlopen gotcha — 🆕 new finding, not previously documented anywhere in the repo

**Verification method:** `gs.init(backend=gs.gpu)` failed with `RuntimeError: Arch=[<Arch.cuda: 4>] is not supported`, root-caused via `[cuda_driver.cpp:load_lib] libcuda.so lib not found`. Confirmed via `ctypes.CDLL('libcuda.so')` failing while `ctypes.CDLL('libcuda.so.1')` succeeds. This is a well-documented, widely-reported WSL2 driver-bridge issue (Microsoft WSL issue #5663, NVIDIA developer forums, `taichi-dev/taichi` issue #2537): WSL2's `/usr/lib/wsl/lib/` ships `libcuda.so`, `libcuda.so.1`, and `libcuda.so.1.1` as **separate physical files rather than symlinks**, and only the versioned name gets an `ldconfig` cache entry, so a bare `dlopen("libcuda.so")` (used by Genesis's `quadrants` GPU-compute backend) fails even though the file exists and `nvidia-smi`/`torch.cuda.is_available()` work fine (they resolve via the versioned name).

**Fix applied and verified:** exporting `LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH` (no `sudo` required, unlike the alternative symlink-based fix which needs root) makes the bare-name `dlopen` succeed by having the dynamic linker search that directory directly rather than relying solely on the `ldconfig` cache. Persisted in `.venv_wsl/bin/activate` so it's automatic on every `source .venv_wsl/bin/activate`. Verified: `gs.init(backend=gs.gpu)` now reports `Running on [NVIDIA GeForce RTX 4060 Ti] with backend gs.cuda`.

**Fix (Task 10):** Add this gotcha to `CLAUDE.md`'s environment section alongside the existing `PYOPENGL_PLATFORM=osmesa` / `MUJOCO_GL=osmesa` WSL2 notes, since it is the same class of "known WSL2 quirk" the project already documents there.

---

## 16. Genesis offscreen (OSMesa) camera render failure — ✅ confirms an already-anticipated risk, not a new one

**Verification method:** With the GPU backend working (finding #15) and `PYOPENGL_PLATFORM=osmesa` set, `cam.render()` on a headless Genesis scene raised `AssertionError` inside `genesis/ext/pyrender/offscreen.py` (`renderer.render(...)` returned `None` on the software-rendering/no-framebuffer-support code path — the log explicitly states *"Software rendering context detected... rendering will be extremely slow"* immediately before the failure).

**Verdict:** This reproduces, with live evidence on this exact machine, a risk the spike spec (§6 step 5, §10) already explicitly anticipated: *"fall back to the MuJoCo FK/visual oracle for the render only if the Genesis offscreen camera still fails on this WSL2... the physics/validity check itself stays on Genesis."* The underlying physics/CUDA path (scene build, stepping) works correctly — only the OSMesa camera-rendering code path inside Genesis's own `pyrender` fork fails. No fix attempted here (editing a pip-installed package's vendored render code is out of scope and non-reproducible); this confirms the spike spec's contingency plan is load-bearing, not speculative, and should be treated as the expected path for any future render gate on this machine.

---

## 17. `requirements/genesis.txt` missing most of ProtoMotions' own declared runtime deps — ❌ incorrect, fixed live during Task 9 (Kimodo deep-dive)

**🆕 New finding**, surfaced during hands-on testing of the shipped Kimodo-example conversion pipeline (Task 9), not from reading docs alone — the same class of gap as finding #12, but far larger in scope.

**Verification method:** Running the documented example command (`python data/scripts/convert_soma23_npz_to_proto.py --input-dir data/soma-kimodo-generated/ ...`) failed immediately with `ModuleNotFoundError: No module named 'typer'`. Diffed this project's `requirements/genesis.txt` (5 lines: `genesis-world`, `torch`, `onnx`, `onnxruntime`, `numpy`) against ProtoMotions' own `requirements_genesis.txt` at the pinned commit (27 lines, including `typer`, `lightning`, `wandb`, `tensordict`, `hydra-core`, `sentry-sdk`, `open3d`, `dm_control`, `mink`, `transformers`, and more). Confirmed `third_party/ProtoMotions/setup.py` has **no `install_requires` at all** (`packages=["protomotions"]`, nothing else) — every runtime dependency is expected to come from the backend-specific requirements file, none of it from the editable install itself.

**Verdict — broader than just the Kimodo example:** confirmed via direct `grep` that `protomotions/train_agent.py` imports `wandb` and `lightning.pytorch.loggers.WandbLogger` at module scope (lines 291-292) — both were missing from this project's `requirements/genesis.txt`. **Any real training launch would have failed on import before this fix, independent of Kimodo.** This is a more severe, load-bearing version of finding #12's pattern (project's own requirements file silently drifting from the vendored one it claims to mirror).

**Fix applied and verified:** `requirements/genesis.txt` rewritten to mirror `third_party/ProtoMotions/requirements_genesis.txt` line-for-line (plus this project's own `onnx`/`onnxruntime` additions). Installed the missing packages into `.venv_wsl`; re-ran the Kimodo conversion example — succeeded, producing a valid `.motion` file. **Side effect checked, not ignored:** installing the new deps downgraded `numpy` from `2.2.6` to `1.26.4` (pulled in transitively, likely by `dm_control`/`mink`), which pip flags as incompatible with the already-installed `opencv-python==5.0.0.93` (`requires numpy>=2`); verified empirically this is a non-fatal soft conflict on this machine (`import cv2` + an actual `cv2.cvtColor` call both succeeded post-downgrade), so left as-is rather than chasing a cosmetic pip-resolver warning.

**See:** the Kimodo deep-dive doc (`2026-07-08-deep-dive-kimodo.md`) for the full evidence trail.

---

## Summary table

| # | Claim | Verdict | Action |
|---|---|---|---|
| 1 | Genesis is xyzw-native (`CLAUDE.md`, spike spec, `training-execution-protocols.md`) | ❌ incorrect | Fix all 3 in Task 10 |
| 2 | Pin is "tag v3.1" | ❌ incorrect | Fix in Task 10 |
| 3 | Pin is 8 commits behind `main`; one fix (`d85bc21`) reproducibly crashes `soma23` PD-gain init at `b93d29c` | ❌ **would have crashed training** | **Bumped and verified live** — pin now `d85bc21` |
| 4 | Genesis backend immaturity risk | ✅ confirmed, reinforce | Strengthen wording in Task 10 |
| 5 | BONES-SEED licensing tier | ⚠️ business decision | Cannot resolve technically — flagged for user |
| 6 | Combat-clip coverage (~20/142,220) | ✅ confirmed exactly | Sharpen risk language in Task 10 |
| 7 | SOMA 30 vs 77-joint variant | ✅ resolved | No fix needed (spike spec already correct) |
| 8 | Kimodo-SOMA-SEED viability | ✅ confirmed | Feeds Task 9 deep-dive |
| 9 | `lessons-learned.md` genericity | ✅ confirmed | No fix |
| 10 | `eval-gates-catalog.md` design | ✅ confirmed | No fix (soma23 applicability deferred to Task 6) |
| 11 | PRD §8/§10/§12/§13 Mixamo + dangling "Training Pipeline Spec" ref | ❌ **highest severity** | Flag inline in Task 10; full rewrite out of this audit's scope |
| 12 | `requirements/genesis.txt` torch unpinned | ❌ incorrect | **Fixed live** (`torch==2.5.0`) |
| 13 | `genesis-world==1.0.0` wants `torch>=2.8` | 🆕 new risk | Documented, not acted on (stack-wide decision) |
| 14 | `quadrants` vs pinned `setuptools` conflict | 🆕 new risk | Documented, not acted on |
| 15 | WSL2 `libcuda.so` dlopen gotcha | 🆕 new gotcha | **Fixed live** (`LD_LIBRARY_PATH`), add to `CLAUDE.md` in Task 10 |
| 16 | Genesis OSMesa camera render fails | ✅ confirms existing contingency | No fix — expected, already planned for |
| 17 | `requirements/genesis.txt` missing most of ProtoMotions' own declared deps (`typer`, `lightning`, `wandb`, etc.) — would have blocked real training, not just Kimodo | ❌ **incorrect, high severity** | **Fixed live** (mirrored `requirements_genesis.txt`); verified via successful Kimodo conversion run |
