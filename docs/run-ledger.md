# Run Ledger

**Scope: full training runs only** (Stage 3 of the pre-run gate ladder in `training-execution-protocols.mdc` — an actual PPO/imitation training run on the real backend). Not for implementation work, eval-gate builds, refactors, or any other code change, however verified — those belong in commit messages, the plan's own checkboxes, or `docs/lessons-learned.md` if the lesson is generic and reusable. One row per run: **Run | Change | Key result | Verdict**, plus a short Decisions entry (confirmed root cause, what was ruled out, next-step decision — no next-run proposals here, those go in a spec file).

This is a fresh start — see `docs/eval-gates-catalog.md` and `docs/lessons-learned.md` for institutional knowledge carried over from the prior project.

---

**Note:** the SOMA-stack spike (below) is not a training run; recorded here as an explicit exception pending a decision on whether this ledger's scope note should be loosened for spikes. See `docs/superpowers/specs/2026-07-09-soma-stack-spike-findings.md` for the full evidence trail.

| Run | Change | Key result | Verdict |
|---|---|---|---|
| soma-stack-spike | Evaluate soma23 + BONES-SEED as replacement motion-supply front end (spec: `2026-07-07-soma-stack-spike-design.md`) | Gate 1a FAIL (shipped mini clip, 7/9 checks); Gate 1b FAIL (Kimodo sample, expected); Gate 1c not executed (HF 401); Gate 2 tractable (pin d85bc21, harness monkeypatches only); Gate 3 licensing/combat coverage unresolved | NO-GO |

Decisions (soma-stack-spike):
- **Confirmed facts:** eval pipeline runs end-to-end on Genesis; self-penetration probe closed; ProtoMotions pin d85bc21 integration cost is low (no vendor patches)
- **Ruled out:** NVIDIA SOMA Retargeter not needed for same-topology target (spec §8); Kimodo NPZ converter path is mechanically functional
- **Next-step decision:** hold soma23/BONES-SEED adoption pending Gate 1c completion (HF access) and root-cause investigation of Gate 1a failures on the shipped mini clip before rebuilding configs/robot against soma23
