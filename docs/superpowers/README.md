# `docs/superpowers/` — navigation

Plans and specs for this project. See `CLAUDE.md` for how these are used (`docs/run-ledger.md` is
the training-run record; specs/plans capture design and implementation work).

## Active work

| File | Role |
|---|---|
| [`specs/2026-07-09-soma-stack-training-pipeline-design.md`](specs/2026-07-09-soma-stack-training-pipeline-design.md) | Main pipeline design — motion supply through ONNX export |
| [`specs/2026-07-16-locomotion-walk-run-training-design.md`](specs/2026-07-16-locomotion-walk-run-training-design.md) | Current phase design — locomotion (walk → run) |
| [`plans/2026-07-16-locomotion-walk-m1.md`](plans/2026-07-16-locomotion-walk-m1.md) | Current implementation plan — M1 single-clip walk probe |

## Reference

Institutional knowledge and findings that remain live — either cited from code/rules or still the
authoritative record of an unresolved or accepted-as-scoped property.

| File | Why it's kept |
|---|---|
| [`specs/2026-07-08-institutional-knowledge-audit.md`](specs/2026-07-08-institutional-knowledge-audit.md) | Pre-training audit index |
| [`specs/2026-07-08-deep-dive-protomotions.md`](specs/2026-07-08-deep-dive-protomotions.md) | ProtoMotions subsystem deep-dive |
| [`specs/2026-07-08-deep-dive-genesis.md`](specs/2026-07-08-deep-dive-genesis.md) | Genesis subsystem deep-dive |
| [`specs/2026-07-08-deep-dive-soma23.md`](specs/2026-07-08-deep-dive-soma23.md) | `soma23` rig deep-dive |
| [`specs/2026-07-08-deep-dive-bones-seed.md`](specs/2026-07-08-deep-dive-bones-seed.md) | BONES-SEED corpus deep-dive |
| [`specs/2026-07-08-deep-dive-kimodo.md`](specs/2026-07-08-deep-dive-kimodo.md) | Kimodo-SOMA-SEED deep-dive |
| [`specs/2026-07-12-stage1-gate-suite-audit.md`](specs/2026-07-12-stage1-gate-suite-audit.md) | Cited by `training-execution-protocols.mdc` and `docs/eval-gates-catalog.md` |
| [`specs/2026-07-10-soma23-left-side-dof-sign-bug-findings.md`](specs/2026-07-10-soma23-left-side-dof-sign-bug-findings.md) | Cited by `knockout/motion/left_x_correction.py`, `knockout/eval/soma23_motion.py` |
| [`specs/2026-07-10-clip-admission-gate-results.md`](specs/2026-07-10-clip-admission-gate-results.md) | Cited by `knockout/eval/harness.py` |
| [`specs/2026-07-15-roll-negative-recovery-asymmetry-diagnostic-design.md`](specs/2026-07-15-roll-negative-recovery-asymmetry-diagnostic-design.md) | Cited by `tools/eval/passive_roll_response.py`; documents the accepted `roll_-10` caveat |

## Archive

`archive/plans/` and `archive/specs/` hold completed work superseded by the runs and decisions they
produced: the SOMA-stack spike, Phase 1 foundation, the eval-gate suite build-out and trim, and the
full Stand (Phase 2) probe/margin/RSI series. Each archived file carries an "Archived" banner.
The durable record of what those runs found lives in [`../run-ledger.md`](../run-ledger.md); consult
the archive only when you need the full design/implementation detail behind a ledger row.
