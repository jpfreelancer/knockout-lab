# Metadata-Driven Clip Selection — Design & Open Questions

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

Date: 2026-07-12. Design spec (feeds a later implementation plan). Investigation record, not a
run-ledger row. Companion to the stand-readiness work
(`2026-07-11-phase1-foundation-and-stand-readiness-design.md`), the uniform-corpus revalidation
(`2026-07-11-soma-uniform-clip-admission-revalidation.md`), and the SOMA-stack spike
(`2026-07-07-soma-stack-spike-design.md`).

## Purpose

Replace ad-hoc clip choice with **metadata-driven selection**: query the BONES-SEED metadata to
assemble a category-scoped training clip set (stand now; walk/run later), instead of relying on
the kinematic `stand_membership` heuristic or the legacy shipped-mini `.pt`. This spec records the
**verified data landscape** and the **design of the select→convert→admit→build flow**, and pins
the decisions/open questions that gate a full implementation plan.

## Verified data landscape (checked this session)

| Artifact | Location | Facts |
|---|---|---|
| **Raw corpus** | `/home/annguyen/src/bones-seed/soma_uniform/bvh/` (outside the workspace) | **142,220 `.bvh`**, date-foldered (`<YYMMDD>/<name>.bvh`). This is the SOMA-uniform BONES-SEED corpus. |
| **Metadata** | `runs/bones_seed_metadata/metadata/seed_metadata_v004.parquet` | **142,220 rows × 51 cols**. Join key `filename` is **1:1 with BVH stems** (`corpus ∩ parquet.filename == 142,220`, zero on either side unmatched). |
| **Legacy mini** | `runs/soma_replay_probe/shipped_mini/soma23_bones_seed_mini.pt` | 61 converted clips, but **only 27/61 names exist in the current corpus / v004 metadata** — a different/older snapshot. **Not a valid substrate for metadata-driven work.** |
| **Converter** | `third_party/ProtoMotions/data/scripts/convert_soma23_bvh_to_proto.py` | **Directory-driven**: walks an input dir, converts every file, output name = input stem, applies a `motion_filter` that silently drops clips failing height/velocity thresholds. **No parquet/selection hook.** |

**Join key decision (resolved):** `parquet.filename` == BVH file stem, 1:1 over the full corpus.
`move_name` is NOT the key (only 89,742/142,220 overlap — it collapses some mirror/variant
naming). Selection therefore keys on `filename`; the BVH is resolved as
`soma_uniform/bvh/<take_date>/<filename>.bvh` (or `basename(move_soma_uniform_path)`).

**Legacy-mini decision (resolved):** the shipped-mini `.pt` is a stale snapshot (44% aligned) and
is **discarded** as the basis for selection. The real pipeline re-derives from corpus+parquet so
the metadata↔clip identity holds by construction. (The mini remains usable only as an existing
eval fixture where its exact contents are already characterized.)

## Design: selection is the source of truth

The flow — identity carried from the parquet row all the way to the trained MotionLib:

```
parquet query (labels) → clip id list (filename)
   → resolve BVH paths (soma_uniform/bvh/<date>/<filename>.bvh)
   → stage selected BVHs into a convert input dir
   → convert_soma23_bvh_to_proto (dir-driven) → per-clip .motion
   → correct on disk (left_x_sign) + provenance
   → clip-admission (data-correctness) per clip
   → build packaged MotionLib .pt (only clips that convert + admit)
```

Because selection starts from parquet rows, the `.pt`'s clip identities are exactly the selected
`filename`s — no fragile after-the-fact join (the 27/61 problem disappears). The converter's
`motion_filter` and clip-admission may still drop clips, so the final set ⊆ selected set (recorded
in a manifest).

## Selection interface (label-driven, per category)

Selection is a parquet predicate returning `filename`s. Verified useful columns:

- **`package`** (8): Locomotion, Communication, Interactions, Dances, Gaming, Everyday, Sport, Other
- **`category`** (20): Basic Locomotion Neutral, Baseline, Gestures, Dancing, Advanced Locomotion,
  Sports, **Martial Arts (20)**, Stunts, Magic, …
- **`content_type_of_movement`** (150): walking, jogging, gesture, dancing, jumping, **standing
  idle**, standing, crawling, kneeling, …
- **`content_body_position`** (57): standing (122k), sitting on floor, crouching, crawling, …
- **`content_horizontal_move` / `content_vertical_move`** (int), `is_mirror` (bool),
  `content_all_rigplay_styles` / `content_uniform_style` (neutral / injured leg / hurry / …),
  free-text `content_natural_desc_*` + `content_technical_description`.

Draft category predicates (to be validated against clip counts + spot render):
- **stand** — `content_type_of_movement in {"standing idle","standing"}` AND
  `content_horizontal_move == 0` AND `content_uniform_style == "neutral"`.
- **walk** — `content_type_of_movement == "walking"` (optionally `content_horizontal_move > 0`).
- **run/jog** — `content_type_of_movement == "jogging"`.
- **combat** — see the data-gap warning below; not a clean predicate.

Label-driven selection should **replace** the kinematic `stand_membership` heuristic as the
*selector*; the kinematic quantities (root travel / dof speed / planted fraction) are retained only
as a cheap **cross-check** on the selected set, not the primary gate.

## Scope

- **Now (Phase-1 probe):** a **single canonical neutral idle** clip (the stack-validation probe —
  single-clip is correct; see the stand-readiness discussion). Selection here = "pick one" from the
  stand predicate. No subsetter needed for one clip.
- **Next:** multi-clip **stand / walk / run** category sets — where the corpus is rich (walking 20k,
  jogging 16k, standing idle 3k). This is where a category-scoped MotionLib is built.
- **Out of scope of this spec (separate workstreams):**
  - **Robustness / domain randomization** — a *different axis* from clip selection. On the Genesis
    backend only `observation_noise` DR ships today; physical DR (friction/mass/CoM) and
    push-perturbation are net-new Genesis-ext engineering. Variants give behavior *coverage*, not
    balance recovery. Track DR as its own spec; do not fold it in here.
  - The **post-training quality gate** (`2026-07-12-post-training-quality-gate-design.md`).

## Combat — a data-supply problem, not a predicate problem

The corpus is nearly empty of genuine combat: **`category == "Martial Arts"` is 20/142,220
(~0.014%)**, and reading them they are *"transition to ready-for-fight stance / dodge"* and
*"punch yourself in the face comically"* — **stance-entry and gags, not strikes/blocks/sparring**.
Keyword searches (punch/kick/fight) are dominated by false positives ("combat-styled *dance*",
"*kicks* an obstacle while walking"). Confirmed against the audit
(`2026-07-08-institutional-knowledge-audit.md` §6) and spike design §"Fight-data coverage".

**Consequence:** no `combat_membership` predicate — kinematic or metadata — can select combat that
isn't there. Combat is a data-acquisition/objective decision, not a selection function:
(a) source a dedicated combat mocap set, (b) use the ~20 stance/dodge clips + combat-styled dances
as an **AMP/ASE style prior** and learn strikes via self-play/task reward, or (c) treat combat as
out-of-scope for the imitation stack. This spec selects what exists (stand/walk/run) and
**flags combat as blocked on data**, not on code.

## Open questions (resolve in/with the plan)

1. **Converter selection glue.** The converter is dir-driven with no selection input. Stage
   selected BVHs into a temp input dir (symlink/copy) vs. add a `--filelist` option (a vendored
   edit — disallowed; must be a wrapper). *Leaning:* a `knockout/motion/` wrapper that stages
   selected `filename`s → calls the converter → collects outputs.
2. **BVH vs the `.npy` path.** `convert_soma23_to_proto.py` consumes `posed_joints`/`joint_rot_mats`
   `.npy`; `convert_soma23_bvh_to_proto.py` consumes BVH. We have BVH. Confirm the BVH converter is
   the supported path and produces the same MotionLib fields the stand pipeline already validated.
3. **Mirror + actor-variant dedup.** Many clips exist as `_M` mirrors and across multiple actors
   (`__A###`). A "walk set" of N should decide: include mirrors? one actor or many? (Diversity vs.
   redundancy.) Selection must dedup/sample deliberately, not just take all rows matching a label.
4. **Per-clip quality still required.** Metadata labels do not guarantee physical validity on the
   rig — every selected clip still goes through correct + clip-admission (data-correctness) +
   contact presence; the convert-time `motion_filter` also drops some. Final set ⊆ selected.
5. **License tier.** BONES-SEED use is an eligibility gate (Academic / <$1M startup / paid) with a
   §6 RL-control-training carve-out; which tier applies is an open business decision (audit §5).
   Selection code is fine to build; large-scale training on it inherits this gate.
6. **Metadata version.** v004 is 1:1 with the current corpus — good. If the corpus is ever updated,
   re-pin the parquet version; never mix (the shipped-mini skew is exactly this failure).

## Task skeleton (to expand into a plan)

1. `knockout/motion/clip_selection.py`: parquet → `filename` list for a category predicate; TDD
   with a small parquet fixture; assert 1:1 corpus join on a sample.
2. Converter-staging wrapper: `filename`s → staged input dir → `convert_soma23_bvh_to_proto` →
   collected `.motion`s (+ manifest of dropped-by-filter clips).
3. Package + correct + admit → category MotionLib `.pt` with provenance (reuse
   `correct_and_admit_lib`); manifest records selected → converted → admitted funnel.
4. Single-clip path for the probe (pick one canonical idle) — the immediate consumer.
5. Validate stand/walk/run predicates: clip counts + spot render (visual oracle) before trusting a
   label.
6. Docs: record the corpus path, join key, and legacy-mini deprecation.

## Why a spec, not yet a plan

The corpus↔metadata join and the legacy-mini deprecation are now resolved, but the converter-
staging mechanism (OQ1/OQ2), mirror/actor dedup policy (OQ3), and per-category predicate
validation (OQ5) need a decision + a fixture before tasks can be written to the no-placeholder
bar. This spec fixes the data landscape so the plan is mechanical.
