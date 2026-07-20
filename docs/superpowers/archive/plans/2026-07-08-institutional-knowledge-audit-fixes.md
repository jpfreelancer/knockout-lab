# Institutional knowledge audit — remaining doc fixes Implementation Plan

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close out `docs/superpowers/specs/2026-07-08-institutional-knowledge-audit.md`'s "Task 10" (doc-correction) obligation completely — fix the four residual gaps verified against the live repo, then reconcile the parent plan's stale checkboxes with the work that actually exists.

**Architecture:** Pure documentation edit, no code/config touched. Every edit is a targeted `StrReplace` against an exact, quoted current string, justified by a citation the audit doc itself already established (no new research). No brainstorming/worktree needed — this is corrective, not creative, and the audit doc is the spec.

**Tech Stack:** Markdown only. Verification is `grep`/`rg`, not a test suite (this repo has no doc-linter).

---

## Pre-flight: what's already done (don't redo)

A `git status`/`git diff` pass against the initial `chore: scaffold clean-restart project` commit confirms the audit's Task 10 is **already substantially applied**, uncommitted, in the working tree:

- Quaternion convention (audit finding #1) — already correctly rewritten in `CLAUDE.md:30`, `.claude/rules/training-execution-protocols.md:29`, `.cursor/rules/training-execution-protocols.mdc:35`, and `docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md:45`. `.claude/rules/genesis-protomotions-practices.md` was already correct (no fix needed, confirmed by the audit itself). **No action.**
- Pin bump to `d85bc21` (finding #3) — already reflected in `CLAUDE.md:7`, `README.md` (setup + tech-stack table), and `.claude/rules/genesis-protomotions-practices.md:27` / `.cursor/rules/genesis-protomotions-practices.mdc:33`. **No action.**
- Pin mislabel "tag v3.1" (finding #2) — already reworded in the spike spec to explain the mislabel mechanism (package-version vs. git-tag confusion). **No action** (except Task 1 below — the date it cites is stale).
- PRD §8/§10/§12/§13 Mixamo staleness (finding #11) — already flagged inline with `⚠ Stale` blockquotes pointing at `CLAUDE.md`/`README.md` as the current source of truth. **No action** (except Task 2 below — the §12 flag needs two specific additions).
- `requirements/genesis.txt` torch pin + missing deps (findings #12, #17) — already fixed live. **No action.**
- `docs/lessons-learned.md` (#9) and `docs/eval-gates-catalog.md` (#10) — confirmed correct as-is by the audit. **No action.**
- Findings #13 (`torch>=2.8` tension) and #14 (`setuptools`/`quadrants` conflict) — correctly left as documented-not-fixed (stack-wide decisions out of this audit's mandate), captured in `docs/superpowers/specs/2026-07-08-deep-dive-genesis.md`. **No action.**
- Finding #5 (BONES-SEED licensing tier) — correctly left as an open business decision, not resolvable technically. **No action on the decision itself** — Task 2/3 below only tighten the *language describing* the decision, per the audit's own fix note.

## Residual gaps (verified live against the current file contents — this is what this plan fixes)

1. **Stale date, contradicts the audit's own correction.** `docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md:20` still reads `2026-05-27` for the `b93d29c` commit date. The audit doc's own §2 states: *"the date above was initially mis-cited in this doc as '2026-05-27' (a transposition)... All occurrences in this repo have been corrected to 2026-05-02."* That claim is false for this one occurrence — it was missed.
2. **Genesis-maturity wording not actually strengthened.** PRD §12's stale-flag blockquote (`docs/knockout-lab-prd.md:224`) says the Genesis-immaturity risk row is *"still accurate and reinforced (audit §4)"* but never restates *why* — the audit's actual finding (community-contributed implementation, upstream-badged `Genesis-untested` vs. versioned `IsaacLab-2.3.0`/`IsaacGym-Preview_4` badges) isn't in the PRD at all. Audit finding #4's fix note explicitly says "strengthen wording."
3. **§6 RL-training carve-out missing from both risk write-ups.** Audit finding #5's fix note says to name *"the binary eligibility gate precisely and the §6 control-policy carve-out."* The PRD §12 flag (`docs/knockout-lab-prd.md:224`) names the eligibility gate but never mentions the §6 carve-out (BONES-SEED's license explicitly permits training RL control policies on the corpus, as distinct from generative/dataset-reproducing models) — this is genuinely good news the audit surfaced and it's absent from both consumer docs. The spike spec's parallel risk bullet (`docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md:114`) doesn't mention it either.
4. **Combat-coverage number not carried into the risk language.** Audit finding #6's fix note says "sharpen risk language" — the PRD flag says only "thin public combat-content coverage" (no number) and the spike spec's §10 risk bullet still says combat coverage is *"unverified"* (`docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md:114`), which is now factually stale — the audit quantified it exactly: **20 "Martial Arts" motions out of 142,220 (~0.014%)**.

Gaps 2–4 both land in the PRD §12 flag (one edit) and the spike spec §10 risk bullet (one edit), so this plan has 4 tasks, not 4×2.

---

### Task 1: Fix the stale commit-date transposition in the spike spec

**Files:**
- Modify: `docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md:20`

- [ ] **Step 1: Confirm the current stale text**

Run: `grep -n "05-27" docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md`
Expected output: one match on line 20 containing `b93d29c\`, 2026-05-27`.

- [ ] **Step 2: Apply the fix**

Replace this exact substring in `docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md`:

```text
(commit `b93d29c`, 2026-05-27 — **not** the `v3.1` tag itself;
```

with:

```text
(commit `b93d29c`, 2026-05-02 — **not** the `v3.1` tag itself;
```

- [ ] **Step 3: Verify the fix and that no other stale occurrence exists**

Run: `grep -rn "05-27" docs/ CLAUDE.md README.md .claude/ .cursor/`
Expected output: no matches anywhere in the repo (the audit doc's own `2026-07-08-institutional-knowledge-audit.md:37` mentions "05-27" only inside a quoted description of the bug being fixed, not as a live stale date — confirm by reading that line and checking it says `*initially mis-cited... as "2026-05-27"*`, i.e. describing the bug, not repeating it as fact elsewhere).

Run: `grep -n "05-02" docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md`
Expected output: one match on line 20 with the corrected date.

- [ ] **Step 4: Commit**

```bash
git add docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md
git commit -m "fix: correct transposed ProtoMotions pin date in spike spec

The audit doc's own correction note (finding #2) claimed this date was
fixed everywhere in the repo; this one occurrence in the spike spec was
missed."
```

---

### Task 2: Strengthen the PRD §12 risk flag (Genesis maturity + licensing carve-out + combat-coverage number)

**Files:**
- Modify: `docs/knockout-lab-prd.md:224`

- [ ] **Step 1: Confirm the current text**

Run: `sed -n '224p' docs/knockout-lab-prd.md`

Expected output (one paragraph, reproduced here for reference):

```text
> **⚠ Stale — see the flag at §8.** The "Motion data / licensing" and "Custom rig / retargeting friction" rows below describe the retired Mixamo pipeline (Adobe Mixamo terms, AMASS contamination). The current licensing risk is **BONES-SEED's** commercial-use eligibility gate (Academic User or Qualifying Startup under $1M revenue, else a paid license — see `docs/superpowers/specs/2026-07-08-institutional-knowledge-audit.md` §5 for the full, current terms and the still-open business decision on which tier this project qualifies for) and the thin public combat-content coverage (audit §6, BONES-SEED deep-dive doc §4). The "Genesis↔ProtoMotions integration immaturity" row below is still accurate and reinforced (audit §4). The "Training Pipeline Spec" reference is dangling.
```

- [ ] **Step 2: Apply the fix**

Replace that exact paragraph in `docs/knockout-lab-prd.md` with:

```text
> **⚠ Stale — see the flag at §8.** The "Motion data / licensing" and "Custom rig / retargeting friction" rows below describe the retired Mixamo pipeline (Adobe Mixamo terms, AMASS contamination). The current licensing risk is **BONES-SEED's** commercial-use eligibility gate (Academic User or Qualifying Startup under $1M revenue, else a paid license — see `docs/superpowers/specs/2026-07-08-institutional-knowledge-audit.md` §5 for the full, current terms and the still-open business decision on which tier this project qualifies for); note the license's **§6 carve-out explicitly permits training RL control policies** (as opposed to generative/dataset-reproducing models) on the corpus once that tier question is resolved — good news the prior framing didn't capture (audit §5). Combat-content coverage is thin and now precisely quantified, not just flagged: the published dataset card shows a dedicated "Martial Arts" category of only **20 motions out of 142,220 (~0.014%)** (audit §6, BONES-SEED deep-dive doc §4). The "Genesis↔ProtoMotions integration immaturity" row below is confirmed and reinforced — Genesis is a **community-contributed** simulator implementation (`protomotions/simulator/genesis/`) badged **`Genesis-untested`** upstream, a stronger maturity gap than "Experimental" alone implies (audit §4). The "Training Pipeline Spec" reference is dangling.
```

- [ ] **Step 3: Verify**

Run: `grep -n "§6 carve-out\|20 motions out of 142,220\|Genesis-untested" docs/knockout-lab-prd.md`
Expected output: three matches, all within the §12 flag paragraph (line 224).

- [ ] **Step 4: Commit**

```bash
git add docs/knockout-lab-prd.md
git commit -m "docs: sharpen PRD §12 risk flag with audit's precise findings

Names the BONES-SEED §6 RL-training carve-out, the exact 20/142,220
combat-clip figure, and the specific upstream Genesis-maturity signals
(community-contributed, badged untested) — the prior flag only
cross-referenced the audit without restating what it found."
```

---

### Task 3: Sharpen the spike spec's combat-coverage/licensing risk bullet

**Files:**
- Modify: `docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md:114`

- [ ] **Step 1: Confirm the current text**

Run: `grep -n "Fight-data coverage" docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md`

Expected output (line 114):

```text
- **Fight-data coverage / license.** BONES-SEED is robotics-motion-oriented (locomotion, everyday, object interaction); combat coverage is unverified, and the open `mini` may be a curated teaser with commercial terms on the full set. → Gate 3.
```

- [ ] **Step 2: Apply the fix**

Replace that exact line in `docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md` with:

```text
- **Fight-data coverage / license.** BONES-SEED is robotics-motion-oriented (locomotion, everyday, object interaction); combat coverage is now quantified, not unverified — the published dataset card's category breakdown shows a dedicated "Martial Arts" category of only 20 motions out of 142,220 (~0.014%), with some additional combat-adjacent content plausibly hiding under "Other"/"Sport" (`docs/superpowers/specs/2026-07-08-institutional-knowledge-audit.md` §6). Licensing is a binary eligibility gate (Academic User, or a Qualifying Startup under $1M annual revenue — else a paid license) with an explicit §6 carve-out permitting RL control-policy training regardless of tier; which tier this project/company qualifies under remains an open business decision (audit §5). → Gate 3.
```

- [ ] **Step 3: Verify**

Run: `grep -n "20 motions out of 142,220\|§6 carve-out" docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md`
Expected output: one match each, both within the updated §10 bullet (around line 114).

- [ ] **Step 4: Commit**

```bash
git add docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md
git commit -m "docs: replace stale 'combat coverage is unverified' claim in spike spec

The audit (published one day after this spike spec) already resolved
this open question with a precise figure; the spike spec's own risk
list hadn't been updated to reflect it."
```

---

### Task 4: Reconcile the parent plan's checkboxes with the work that actually exists

**Files:**
- Modify: `docs/superpowers/plans/2026-07-08-pretraining-audit-and-deep-dive.md`

**Context:** `docs/superpowers/plans/2026-07-08-pretraining-audit-and-deep-dive.md` is the plan that produced the audit doc and all five deep-dive docs. Every task's checkboxes are still `- [ ]` even though the corresponding artifacts exist and are evidenced (audit doc, 5 deep-dive docs, corrected `README.md`/`CLAUDE.md`/rules/PRD/spike-spec, live environment fixes). Per `CLAUDE.md` "How to execute plans" rule 3, a task is only DONE once there's a written evidence map — this step produces that map inline in the plan file so the record is accurate, rather than leaving a permanently-misleading unchecked plan next to completed work.

- [ ] **Step 1: Build the evidence map (read-only, no file edits yet)**

For each task in the parent plan, confirm the artifact exists and cite it:

| Task | Evidence |
|---|---|
| 1 — Formalize plan | `docs/superpowers/plans/2026-07-08-pretraining-audit-and-deep-dive.md` exists (already marked done) |
| 2 — Environment setup | `.venv_wsl/` exists; `third_party/ProtoMotions/` exists, checked out at `d85bc21` per `CLAUDE.md:7` (bumped past the original `b93d29c` target per Task 8's decision — confirm via `git -C third_party/ProtoMotions log -1 --format='%H %s'`) |
| 3 — Audit institutional knowledge | `docs/superpowers/specs/2026-07-08-institutional-knowledge-audit.md` exists, 17 findings, summary table |
| 4 — Deep-dive ProtoMotions | `docs/superpowers/specs/2026-07-08-deep-dive-protomotions.md` exists |
| 5 — Deep-dive Genesis | `docs/superpowers/specs/2026-07-08-deep-dive-genesis.md` exists |
| 6 — Deep-dive soma23 | `docs/superpowers/specs/2026-07-08-deep-dive-soma23.md` exists |
| 7 — Deep-dive BONES-SEED | `docs/superpowers/specs/2026-07-08-deep-dive-bones-seed.md` exists |
| 8 — Pin freshness check | Audit finding #3 documents the decision (bump to `d85bc21`) with reasoning and live verification |
| 9 — Deep-dive Kimodo | `docs/superpowers/specs/2026-07-08-deep-dive-kimodo.md` exists |
| 10 — Update docs | `README.md`, `CLAUDE.md`, `.claude/rules/*`, `.cursor/rules/*`, `docs/knockout-lab-prd.md`, spike spec all show corrective diffs (`git diff` against the scaffold commit) — plus Tasks 1–3 of *this* plan close the last residual gaps |

Run: `git -C third_party/ProtoMotions log -1 --format='%H %s'` to confirm the checked-out commit for the Task 2 row above.
Expected output: `d85bc21...` and a commit message consistent with "Fix MJCF NumPy scalar control parsing".

- [ ] **Step 2: Check off every completed step in the parent plan**

In `docs/superpowers/plans/2026-07-08-pretraining-audit-and-deep-dive.md`, change every remaining `- [ ]` to `- [x]` for Tasks 2 through 10 (Task 1 is already checked), since Step 1's evidence map confirms each is done.

- [ ] **Step 3: Add a completion note to the parent plan**

Append this line immediately after the plan's final line (`- **Deliverables:** one dated findings doc per deep-dive/audit task under \`docs/superpowers/specs/\`, plus corrected \`README.md\`/\`CLAUDE.md\`/rules as the final exit artifact.`):

```text

**Completion note (2026-07-08):** All tasks confirmed done via the evidence map in `docs/superpowers/plans/2026-07-08-institutional-knowledge-audit-fixes.md` Task 4. The four residual gaps that evidence map surfaced (a stale date transposition and three under-specified risk write-ups) were closed by that same follow-on plan's Tasks 1–3.
```

- [ ] **Step 4: Verify**

Run: `grep -c '\- \[ \]' docs/superpowers/plans/2026-07-08-pretraining-audit-and-deep-dive.md`
Expected output: `0` (no unchecked steps remain).

- [ ] **Step 5: Commit**

```bash
git add docs/superpowers/plans/2026-07-08-pretraining-audit-and-deep-dive.md
git commit -m "docs: reconcile pre-training audit plan checkboxes with completed work

Every task's artifact already existed uncommitted in the working tree;
the plan's checkboxes never reflected that. Adds the evidence map and
checks off completed steps per CLAUDE.md's plan-execution rule 3."
```

---

### Task 5: Final repo-wide consistency sweep

**Files:**
- Read only: `README.md`, `CLAUDE.md`, `.claude/rules/*.md`, `.cursor/rules/*.mdc`, `docs/knockout-lab-prd.md`, `docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md`, `docs/superpowers/specs/2026-07-08-institutional-knowledge-audit.md`

- [ ] **Step 1: Confirm no doc still asserts a finding the audit marked stale/incorrect**

Run each of these and confirm the expected result:

```bash
grep -rn "xyzw-native\|Genesis.*xyzw" README.md CLAUDE.md .claude/ .cursor/ docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md
```
Expected: no matches (the stale "Genesis is xyzw-native" claim from finding #1 is gone everywhere).

```bash
grep -rn "tag v3.1" README.md CLAUDE.md docs/
```
Expected: no matches (finding #2's mislabel is gone).

```bash
grep -n "05-27" docs/ CLAUDE.md README.md .claude/ .cursor/ -r
```
Expected: no matches (Task 1 of this plan closed the last one).

- [ ] **Step 2: Confirm the four residual-gap fixes are all present**

```bash
grep -n "2026-05-02" docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md
grep -n "§6 carve-out" docs/knockout-lab-prd.md docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md
grep -n "20 motions out of 142,220\|20/142,220" docs/knockout-lab-prd.md docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md
grep -n "Genesis-untested" docs/knockout-lab-prd.md
```
Expected: at least one match for each command.

- [ ] **Step 3: Confirm the parent plan has zero unchecked steps**

Run: `grep -c '\- \[ \]' docs/superpowers/plans/2026-07-08-pretraining-audit-and-deep-dive.md`
Expected output: `0`

- [ ] **Step 4: No commit needed** — this task is verification-only, over commits already made in Tasks 1–4.

---

## Self-review

**1. Spec coverage:** Every stale/incorrect or under-specified finding in the audit's summary table (`docs/superpowers/specs/2026-07-08-institutional-knowledge-audit.md`, findings #1–#17) is either already fixed (Pre-flight section, verified via live file reads) or fixed by Tasks 1–3 (the date transposition, the Genesis-maturity wording, the §6 licensing carve-out, the combat-coverage number). Findings #5, #13, #14 are correctly left as open business/stack-wide decisions per the audit's own instruction not to resolve them unilaterally — this plan only tightens how those open decisions are *described*, never resolves them. Task 4 closes the process gap (plan/reality checkbox mismatch) that isn't a numbered audit finding but is a direct consequence of implementing this audit properly per `CLAUDE.md` rule 3.

**2. Placeholder scan:** No "TBD"/"fill in"/"similar to Task N" — every step quotes the exact current string and the exact replacement string.

**3. Type/reference consistency:** File paths and line numbers were re-confirmed via direct reads and `grep` immediately before writing this plan (2026-07-08 session), not assumed from the audit doc's own line numbers, which could drift.

---

**Plan complete and saved to `docs/superpowers/plans/2026-07-08-institutional-knowledge-audit-fixes.md`.** Two execution options:

**1. Subagent-Driven (recommended)** — I dispatch a fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** — Execute tasks in this session using executing-plans, batch execution with checkpoints

**Which approach?**
