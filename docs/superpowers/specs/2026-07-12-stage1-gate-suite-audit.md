# Stage-1 Gate-Suite Audit — Suitability for the Mimic Training Stack

Date: 2026-07-12. Investigation/gate-bugfix record (not a run-ledger row).

## Question

Independently (from code, not from the Phase-1 plan's intent), is the pre-run gate
ladder — and specifically the Stage-1 probe suite — a *valid* readiness check for the
training stack we actually run? This was triggered by `zero_action_lean` (Stage-1 rung 3)
hard-failing at ~89.7° topple of the default pose, and the question of whether tuning
`default_dof_pos` to satisfy that gate is even the right work.

## What the training stack actually is (grounded)

- **ProtoMotions Mimic (imitation tracking)** on Genesis; `control_type=BUILT_IN_PD`
  (`third_party/ProtoMotions/protomotions/robot_configs/soma23.py`).
- Reward is the vendored motion-tracking recipe **verbatim** — `configs/experiment/mimic_stand.py`
  re-exports `examples/experiments/mimic/mlp.py` with no coef/shape change.
- It **resets to reference-clip frames and actively tracks them** (reference-state init).
  The eval harness pins `init_start_prob=1.0` so "every reset lands exactly" on a motion
  frame (`knockout/eval/harness.py:171–175`); reward is per-frame tracking error.
- The policy **never** starts from the neutral zero pose and is **never** scored on holding
  still under zero action. "Stand" = tracking a stand/crouch clip (`crouch_soma23.pt` ships).

Consequence for the audit: a readiness gate for this stack must answer *"is the reference
stand/crouch clip physically admissible and trackable on the rig?"* — **not** *"does the
neutral pose passively stand under zero action?"* Those are different questions.

## Full gate inventory (what exists, where)

| Gate suite | File | Enforced by |
|---|---|---|
| Stage-1 rig probes | `knockout/eval/suites/stage1_probes.py` (CLI `tools/eval/check_stage1.py`) | **nothing** (manual CLI) |
| Obs faithfulness | `knockout/eval/suites/obs_faithfulness.py` (CLI `tools/eval/check_obs.py`) | **nothing** (manual CLI) |
| Clip admission | `knockout/eval/suites/clip_admission.py` (CLI `tools/eval/admit_clips.py`) | **factory** — `load_training_motion_lib` refuses unadmitted data |
| Default-pose / clip render | `knockout/eval/render.py` (CLIs `render_motion.py`, `visualize_motion_genesis.py`) | **nothing** (manual CLI) |
| Config-wiring | `tools/train/launch_stand_short_probe.py` (`assert_exact_epochs` vs `resolved_configs.pt`) | **launcher** |

Batch admission (`knockout/motion/correct_and_admit_lib.py`) runs clip-admission +
stand-membership per clip and stamps `admission_passed` into digest-bound provenance; the
factory then hard-refuses to load anything without a passing, digest-matching, gate-version-
matching provenance. This is the one gate that is actually wired into the training path.

## Probe-by-probe audit (protocol §1 table vs implementation)

Protocol table lives in `.cursor/rules/training-execution-protocols.mdc` §1.

| # | Protocol probe / pass-signal | Implemented? | Fidelity verdict |
|---|---|---|---|
| 1 | Zero-action hold — **topple time** above min | Partial | Impl measures **lean angle** (`zero_action_lean`), not topple *time*. Different criterion than the protocol names. |
| 2 | Bounded random-action — NaN/Inf | Yes (`finite_states_under_bounded_random`) | **Good.** Checks wiring, not values; off-distribution safe. |
| 3 | Joint-limit clamp vs MJCF | Yes (`joint_positions_within_clamp`) | OK. Measured at nominal pose (t=0); soma23 limits are all ±π so this is near-vacuous for this rig. |
| 4 | Torque saturation **under zero action** | Yes (`torque_below_saturation`) | Minor: reads `dof_forces` **after the 50 random-action steps**, not under zero action. Wrong phase for the stated purpose. |
| 5 | Contact-force noise floor (calibrate fall detector) | Partial (`contact_noise_below_floor`) | Impl gates a **binary** noise fraction, not a **force** floor; does not calibrate a termination threshold as the protocol intends. |
| 6 | Equilibrium honesty — gate on **lean ≥200 steps** | Yes (`zero_action_lean` @ 250) | Window length good. **But hard-blocks on passive instability — see Critical Finding A.** |
| 7 | Default-pose render (front+side) | Yes (`render.py`) but **not wired** into any ladder/launch gate | Exists; not enforced. |
| 8 | **Foot collision geometry** — capsule/flat, no penetration | **Wrong instrument** (`foot_geometry_plausible`) | Reads foot-body Z **after 250+50 steps on an already-fallen robot** — a post-topple resting height, not collision geometry/penetration. See Critical Finding B. |
| 9 | **Clip validity** — kinematic replay on rig | Yes (`clip_admission.py`) — thorough | **Good and enforced.** Incl. `foot_up_axis_near_vertical` (the lesson-3.7 sole-flatness check) on *clip* poses. Honestly records `dynamic_trackability: "unverified"`. |
| 10 | **Obs faithfulness** | Yes (`obs_faithfulness.py`) | **Good.** Quaternion-once, DOF order, forced-tilt projected gravity, post-reset contact, contact-buffer order. Highest-leverage bug-class prevention, well-matched. |
| 11 | Config-wired (`resolved_configs.pt`) | Partial (`launch_stand_short_probe.py`) | Enforces **epochs only**; other changed knobs not checked. |

Stage-0 replay and the Stage-1 "checkpoint replay under new config" are **not implemented**
— correctly N/A pre-first-run (no saved rollout or checkpoint exists yet).

## Ladder-level structure & enforcement

- **Stage 0 (replay):** N/A (no rollout yet). Fine.
- **Stage 1 (probes + checkpoint replay):** the four suites exist as **separate manual CLIs**.
  They are **not orchestrated into one Stage-1 gate**, and the launcher runs **none** of them
  except transitive clip-admission (via the factory load preflight). Obs-faithfulness, render,
  and the rig probes are not enforced before a launch.
- **Stage 2 (short probe):** `launch_stand_short_probe.py`. Enforces admission preflight +
  epoch config-wiring. **Does not call `run_stage1_probes` / `run_obs_faithfulness`.**
- **Stage 3 (full + visual):** manual.

So the "hard-block ladder" is aspirational for everything except clip admission and epoch
wiring. The cheapest failure-elimination stage is not actually gating the launch path.

## Critical findings

**A. `zero_action_lean` hard-blocks passive instability — contradicts the lesson it cites.**
Lesson 3.4: *"a policy can actively compensate … and sustain a long stand even while the same
pose falls quickly under zero action … treat sub-centimeter residual instability as a simulator
property, not a training blocker."* Protocol probe #6 itself says *"the policy can delay but not
prevent a fall."* Yet the implementation is a hard `lean ≤ 0.20 rad @ 250 steps` fail
(`gate_profiles.py`, `stage1_probes.py`). This over-blocks: it red-lights a rig the policy could
stabilize, on a pose (default zeros) the policy never occupies.

**B. `foot_geometry` measures the wrong thing.** Protocol probe #8 is foot *collision* geometry
(penetration / sole contact). The implementation reads foot-body Z after the whole 300-step
window — the resting height of a fallen robot. The *correct* sole-flatness instrument
(`foot_up_axis_near_vertical`) already exists in `clip_admission` but is applied to clip poses,
never to the nominal/reference stance in the rig probe.

**C. Threshold provenance.** `zero_action_lean_max_rad=0.20`, the 250-step window, and the
other `STAND_READINESS_V1` values are declared with **no derivation** and no recorded reason.
A hard-blocking premise-check on an underived criterion is the mirror image of the forbidden
"retune the threshold to green the ladder."

**D. The mimic-appropriate rig premise-check is absent.** The catalog lists
"Stabilizability (constrained-dynamics LQR + Genesis empirical hold)" — *is the reference pose
actively holdable?* — as a named gate (`docs/eval-gates-catalog.md`). It is **not implemented**.
The implemented rig check asks the wrong question (passive hold of the default zero pose)
instead of the right one (active hold / trackability of the reference stand pose).

## Suitability verdict

The gate library splits cleanly:

- **Data/obs/config gates are suitable and (for clip admission) correctly enforced.** Clip
  admission validates the actual reference clips on the real rig — including sole-flatness —
  and is the load-bearing, mimic-appropriate premise-check. Obs faithfulness and provenance/
  config-wiring are sound.
- **The Stage-1 zero-action rig suite is mismatched.** It defines "stand readiness" as
  *"the neutral pose passively stands still under zero action"* when the training objective is
  *"the stand/crouch clip is trackable on the rig."* Its two weakest checks (`zero_action_lean`
  hard-block, `foot_geometry` post-topple) are both flawed **and** aimed at a phantom pose the
  policy never occupies.

**Direct consequence:** tuning `default_dof_pos` so the zero pose passively stands is chasing a
gate that does not reflect the training objective. The rig may be fully fine for tracking a
crouch clip while permanently failing `zero_action_lean`. The correct next diagnostic is to run
**clip admission on the actual stand/crouch clip** (kinematic validity) and a **stabilizability
hold** (active hold of the reference pose on Genesis) — not a passive zero-pose stand.

## Findings → actions

Decoupled (correctness regardless of the reframe) — done in this pass:
- **B — `foot_geometry` measurement timing:** now captured at the **nominal pose (t=0)**,
  before the zero-action window, instead of after 300 steps on a fallen robot
  (`knockout/eval/suites/stage1_probes.py`). Verified: the check now reports spawn-pose foot
  heights (min 0.011 m, max 0.062 m — feet float above ground at spawn) instead of the
  post-topple 0.049–0.188 m. Strictly more correct under any reframe; unit tests still pass.
  NOTE: the *upgrade* to a real sole-flatness/orientation check (reuse `foot_up_axis_near_vertical`)
  and the question of whether it should target the **reference** stance rather than the default
  zero pose are coupled to the reframe (finding D) and deferred.

Coupled to the passive-vs-active reframe (surfaced as a decision, not changed unilaterally):
- **A — demote `zero_action_lean`** from hard-block to diagnostic (keep it — it still catches
  reset/equilibrium-target bugs and gross rig breakage — but do not block trainability on it).
- **Launcher wiring** — wiring the Stage-1 suite as a hard block is only sensible *after* A;
  wiring it as-is would block every launch on a possibly-irrelevant criterion.
- **C — threshold derivation** — the value of `zero_action_lean_max_rad` depends on whether it
  is a passive-stability block or an active-hold diagnostic; derive it only after the reframe.
- **D — add the stabilizability / active-hold premise-check** on the reference stand pose (the
  mimic-appropriate rig gate the suite is missing).

## Decision (2026-07-12): keep only training-quality + signal-integrity gates

Directive: keep only the gates that guarantee the policy **actually learned**; stop gating on
"unqualified rig / pose / physics." Rationale accepted: **the tracking-quality metric is the
universal backstop** — a bad rig/pose/physics shows up as bad tracking, so a separate physics
premise-check is redundant. Only gates catching what the tracking metric *cannot self-detect*
(a corrupt observation or a corrupt clip) are additionally required.

Confirmed keep/drop/build partition:

- **KEEP — training quality (the "policy learned" gate):** tracking-error vs baseline,
  `explained_variance ≥ min`, `kl_max_per_dim ≤ cap`, `action_std` drift ≤ cap.
- **KEEP — signal integrity:** obs-faithfulness (one-time rig setup); clip **data-correctness**
  (`finite_motion_data`, `left_right_sides_not_swapped`, `bone_length_invariant`,
  `load_fidelity_to_reference`, `reference_contacts_present`); config-wired assertion.
- **DROP — rig/pose/physics premise-checks:** the entire Stage-1 zero-action suite
  (`stage1_probes` checks + suite + CLI + test; the four rig thresholds in the profile) and
  clip-admission's physics checks (`self_penetration_within_bound`, `foot_slide_within_bound`,
  `root_xy_within_foot_stance_hull`, `foot_up_axis_near_vertical`, `joint_angles_within_generic_ceiling`).

**Blocking finding — the KEEP gate is not implemented.** The training-quality thresholds
(`explained_variance_min`, `tracking_offbaseline_gt_error_max`, `action_std_drift_max`,
`kl_max_per_dim`) are declared in the profile and tested for *existence*, but **no code evaluates
a run's metrics against them** — `ppo_diagnostics.py` is a logging/key contract, and the launcher
only asserts epoch count + config-wiring. So the outcome is not merely deletion: the essential
gate must be **built** (a run-metrics → pass/fail evaluator against the profile), and it needs a
metrics source (`metrics.jsonl` schema) and a baseline artifact that **does not exist yet** (no
run has been executed). This has design unknowns that warrant a short plan, not immediate code.

**Governing-document conflict (needs approval).** `.cursor/rules/training-execution-protocols.mdc`
§1 and `CLAUDE.md` both *mandate* the pre-run gate ladder including the zero-action / physics
probes on the real backend. Removing those gates contradicts the operating contract; the rule and
CLAUDE.md must be updated to match this decision. Not done unilaterally.
