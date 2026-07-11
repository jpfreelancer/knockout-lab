# Eval Gates Catalog

Every eval gate/probe built across the prior project's run history, cataloged by **name, purpose, and pass signal only** — no implementation is carried over. Use this when rebuilding the eval-gate library against `soma23`: it tells you what to (re)build and, where a past run surfaced a false-green failure mode, what pitfall not to reintroduce.

Naming note: per `.claude/rules/clean-code.md` and `CLAUDE.md`, gates are named by function, never by a phase/gate id (F1, P3, …). The ids below are historical references only, kept out of code.

---

## Stage-1 probe suite

Cheap, fast (<5 min total), run before any training launch. See `.claude/rules/training-execution-protocols.md` §1 for the full gate-ladder context.

| Name | Purpose | Pass signal |
|---|---|---|
| Zero-action equilibrium hold | Measure passive topple time from the nominal pose | Topple time above a minimum threshold |
| Bounded random-action stability | Catch NaN/Inf under random-but-bounded actions | Zero NaN/Inf, no explosion |
| Joint-limit clamp check | Actuation commands vs MJCF joint limits | Zero unexpected clamps (or a documented offset) |
| Torque saturation check | Zero-action holding torque vs actuator effort limits | No joint saturates |
| Contact-force noise floor | Establish the fall-detector threshold | Max upper-body contact force ≪ termination threshold |
| Equilibrium honesty | Zero-action harness, ≥200 steps | Gate on **lean** (horizontal projected gravity) over the full window, not just CoM-at-t=0 — a spawn static-stability check alone is necessary but not sufficient; a policy can delay a fall without preventing it |
| Default-pose render sanity | Front + side render of the nominal pose | Plausible standing humanoid |
| Foot collision geometry | Contact-geometry sanity for the foot links | Capsule/flat contact, no penetration |
| Clip validity | Kinematic replay of each admitted clip on the rig | No foot-slide/self-penetration beyond bound; pose-error within bound; visually sane |
| Obs faithfulness | Forced-tilt projected gravity, joint-pos channel order, post-reset contact, quaternion convention | All four hold |
| Config-wired check | Confirm a changed knob actually reached the resolved config | Present in `resolved_configs.pt` (resume ignores `--overrides`) |

## Named gates from run history

These emerged from actual campaign runs, each solving a specific false-green or blind-spot failure. Carry the *concept* and the *pitfall* forward; rebuild the implementation against `soma23`.

- **Reachability (static-oracle, support-polygon)** — Purpose: is a stance's center-of-mass within its support polygon, i.e. statically reachable at all? Pass signal: CoM_xy falls inside the polygon built from foot contact geometry. **Pitfall:** build the polygon only from foot-contact corners that are actually at ground height — not the full XY projection of every foot-box corner regardless of z. A tilted foot presents a phantom full-size footprint under the naive projection and produces a false "reachable" verdict.

- **Stabilizability (constrained-dynamics LQR + Genesis empirical hold)** — Purpose: is a stance *actively* holdable by some controller, not just statically reachable? Pass signal: an empirical hold on the real backend (fixed-PD baseline + at least one feedback controller) succeeds, cross-checked against an analytic constrained-dynamics LQR verdict. **Pitfall:** an analytic linearization that welds all foot-contact points bilaterally can read "stabilizable" (Hurwitz) even when the real rig only has unilateral edge/heel contact and lacks the assumed contact area. Trust the empirical backend result over the analytic one when they disagree — the analytic model certifies the idealization, not the rig.

- **Contact-geometry / sole-flatness** — Purpose: is the stance's foot sole coplanar with the ground — not merely within the horizontal footprint? Pass signal: every foot-contact corner sits at ground height within tolerance, and the contact-surface normal is ≈ vertical. **Pitfall (why this gate exists at all):** a stance with both feet pitched ~28° toe-up passed every other gate in the suite — FK self-consistency, footprint-XY reachability, and foot-under-base pose-sanity — while being physically unholdable (the heel-only contact has near-zero moment arm to arrest base pitch). Every gate that only checks a *horizontal projection* of foot geometry is blind to sole tilt; this is the missing orthogonal check.

- **Pose-sanity** — Purpose: foot-under-base XY invariant, plus a direction-aware knee-flex check. Pass signal: both hold. **Pitfall:** a magnitude-only hinge-flexion check (does this joint move the end-effector at all) passes a joint moving in the *wrong* direction — e.g. a twist axis mistaken for a bend axis. Always check the signed direction of a hinge's effect, not just that it has an effect. **Clip-admission `root_xy_within_foot_stance_hull`:** the support check is a centroid circle (max radius from planted-body centroid + margin), not a convex hull of sole-corner geometry — it does not claim static-oracle reachability.

- **ONNX/inference parity** — Purpose: does the exported ONNX policy match the training-time actor on the same observation? Pass signal: outputs agree within tolerance.

- **Contact-match reward guard** — Purpose: does the contact-match reward term degrade gracefully when a clip carries no reference contacts? Pass signal: the term is inert (zero) with no error on a zero-contact clip.

## Cross-cutting lessons (see `docs/lessons-learned.md` for the full generic writeups)

- A gate that checks a **projection or magnitude** of a geometric quantity is blind to its orthogonal **orientation/direction** component. When a defect slips through an entire gate suite, check whether every gate happened to measure the same projection and none measured the perpendicular one (`lessons-learned.md` §1, §3.7, §8).
- A "stabilizable" verdict from an idealized analytic model is necessary but not sufficient — always cross-check against an empirical hold on the real backend (`lessons-learned.md` §3.8).
- Gates eliminate obvious failure; they do not predict success. A green suite is not evidence a policy is trainable on the admitted rig/clip — only that the obvious failure modes checked for are absent.
