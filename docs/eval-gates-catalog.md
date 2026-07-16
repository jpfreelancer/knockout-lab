# Eval Gates Catalog

Every eval gate/probe built across the prior project's run history, cataloged by **name, purpose, and pass signal only** — no implementation is carried over. Use this when rebuilding the eval-gate library against `soma23`: it tells you what to (re)build and, where a past run surfaced a false-green failure mode, what pitfall not to reintroduce.

Naming note: per `.claude/rules/clean-code.md` and `CLAUDE.md`, gates are named by function, never by a phase/gate id (F1, P3, …). The ids below are historical references only, kept out of code.

**Gate model (2026-07-12):** pre-training faithfulness gates → train → post-training training-quality + visual. Audit: `docs/superpowers/specs/2026-07-12-stage1-gate-suite-audit.md`. The tracking-quality metric is the universal backstop — rig/pose/physics premise-checks are retired as redundant.

---

## Pre-training gates (active)

| Name | Purpose | Pass signal | Runs when |
|---|---|---|---|
| **Obs faithfulness** | Env/rig wiring correct before any training | Forced-tilt projected gravity, joint-pos channel order, post-reset contact, quaternion converted once (Genesis wxyz ↔ ProtoMotions xyzw) | Once per rig/env change |
| **Clip-admission — data-correctness** | Motion supply data is not corrupt | Finite motion data, bone-length invariant, load-fidelity (orientation-space), reference-contacts present, left/right handedness | Once per clip-set |
| **Config-wired check** | Changed knob actually loaded | Present in `resolved_configs.pt` (resume ignores `--overrides`) | Every run |

## Post-training gates (active)

| Name | Purpose | Pass signal | Runs when |
|---|---|---|---|
| **Training-quality metrics** | Policy actually learned | TB parse (`critic/explained_variance`, `actor/std_mean` drift when logged) + `eval/gt_error/mean` from TB or post-hoc `tools/eval/eval_checkpoint.py`; advisory on short probe | Short probe + full run (`tools/eval/check_training_quality.py`) |
| **Deterministic checkpoint eval** | Deployable-policy tracking when in-run `eval/*` absent | `eval/gt_error/mean`, `eval/success_rate` via MimicEvaluator (`tools/eval/eval_checkpoint.py`) | Post-training when `eval_metrics_every` exceeds run length |
| **Policy visual** | Behavior is real, not a metric artifact | MuJoCo oracle front+side from deterministic rollout (`tools/eval/render_policy.py`) | Post-training (mandatory before ledger close) |
| **Margin eval (root orientation)** | Recovery margin under reference-centered pitch/roll kicks (body-axis ±{5,10,15}° about the clip's own spawn pose) vs the reference (δ=0) clean baseline; fairness invariant = geodesic-to-reference (equal for ±δ) | Report-only JSON (`margin_report.json`, `kick_frame: reference_body`); compare-to 0.45 m printed, not a hard gate. Supersedes heading-yaw-strip v2 (`2026-07-13-heading-relative-margin-kick-design.md`) and world-fixed v1 (`2026-07-12-margin-roll-asymmetry-investigation.md`); see `2026-07-13-reference-centered-margin-eval-design.md`. | After clean-spawn det eval PASSes (`tools/eval/eval_margin.py`) |
| **ONNX/inference parity** | Shipped policy equals trained actor | Outputs agree within tolerance | At ONNX export |
| **Contact-match reward guard** | Contact-match term inert without reference contacts | Zero with no error on zero-contact clip | At export / eval |

---

## Stage-1 zero-action rig probe suite — RETIRED 2026-07-12

**Reason:** rig/pose/physics premise-checks are redundant to the post-training tracking gate — a bad rig manifests as bad tracking. Audit: `docs/superpowers/specs/2026-07-12-stage1-gate-suite-audit.md`.

Historical probes (implementation deleted):

| Name | Purpose | Pass signal |
|---|---|---|
| Zero-action equilibrium hold | Measure passive topple time from the nominal pose | Topple time above a minimum threshold |
| Bounded random-action stability | Catch NaN/Inf under random-but-bounded actions | Zero NaN/Inf, no explosion |
| Joint-limit clamp check | Actuation commands vs MJCF joint limits | Zero unexpected clamps (or a documented offset) |
| Torque saturation check | Zero-action holding torque vs actuator effort limits | No joint saturates |
| Contact-force noise floor | Establish the fall-detector threshold | Max upper-body contact force ≪ termination threshold |
| Equilibrium honesty | Zero-action harness, ≥200 steps | Gate on **lean** over the full window |
| Default-pose render sanity | Front + side render of the nominal pose | Plausible standing humanoid |
| Foot collision geometry | Contact-geometry sanity for the foot links | Capsule/flat contact, no penetration |

Obs-faithfulness, clip-admission (data-correctness), and config-wired moved to **Pre-training gates** above.

---

## Named gates from run history

These emerged from actual campaign runs. **Reachability, stabilizability, sole-flatness, and pose-sanity are RETIRED 2026-07-12** for the same reason as Stage-1 — the tracking backstop catches physical implausibility. **Pitfall text is retained** as institutional knowledge if a stance gate is ever rebuilt.

- **Reachability (static-oracle, support-polygon)** — *RETIRED 2026-07-12.* Purpose: is a stance's center-of-mass within its support polygon? **Pitfall:** build the polygon only from foot-contact corners that are actually at ground height — not the full XY projection of every foot-box corner regardless of z.

- **Stabilizability (constrained-dynamics LQR + Genesis empirical hold)** — *RETIRED 2026-07-12.* Purpose: is a stance *actively* holdable? **Pitfall:** an analytic linearization that welds all foot-contact points bilaterally can read "stabilizable" even when the real rig only has unilateral edge contact. Trust the empirical backend over the analytic model.

- **Contact-geometry / sole-flatness** — *RETIRED 2026-07-12 from clip-admission physics checks.* Purpose: foot sole coplanar with ground. **Pitfall:** a stance with feet pitched toe-up passed every horizontal-projection gate while being physically unholdable — every gate that only checks a *horizontal projection* is blind to sole tilt.

- **Pose-sanity** — *RETIRED 2026-07-12.* Purpose: foot-under-base XY invariant + signed knee-flex direction. **Pitfall:** magnitude-only hinge-flexion passes a joint moving in the *wrong* direction.

- **Clip-admission physics checks** (self-penetration, foot-slide, stance-hull, joint ceiling) — *RETIRED 2026-07-12.* Data-correctness checks remain active (see Pre-training gates).

## Cross-cutting lessons (see `docs/lessons-learned.md` for the full generic writeups)

- A gate that checks a **projection or magnitude** of a geometric quantity is blind to its orthogonal **orientation/direction** component. When a defect slips through an entire gate suite, check whether every gate happened to measure the same projection and none measured the perpendicular one (`lessons-learned.md` §1, §3.7, §8).
- A "stabilizable" verdict from an idealized analytic model is necessary but not sufficient — always cross-check against an empirical hold on the real backend (`lessons-learned.md` §3.8).
- Gates eliminate obvious failure; they do not predict success. A green pre-training suite is not evidence a policy will learn — only that signal integrity holds. The post-training tracking gate + visual gate answer "did it learn?"
