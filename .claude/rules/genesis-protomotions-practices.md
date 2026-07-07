# Genesis backend + ProtoMotions practices

ProtoMotions owns the env, training loop, and simulator abstraction. These rules cover (a) Genesis-backend facts that still bite when authoring the rig / MJCF / `KinematicInfo` / converter or any custom MdpComponent, and (b) ProtoMotions code rules. The bespoke rsl-rl rules are retired.

## Genesis backend facts (verify each before training)

**Quaternion — two layers, convert exactly once.** ProtoMotions **"common" is `xyzw`** (what `get_root_state().root_rot` returns); the **Genesis simulator/entity is `wxyz`** (`GenesisSimulatorConfig.w_last=False` documents this, and a raw `gs.RigidEntity` qpos / `get_quat()` is `wxyz` — verified by a 90° yaw test). The simulator's `data_conversion` converts between them at the env boundary, so going through ProtoMotions you read `xyzw`; only when **writing raw entity qpos directly** (e.g. a standalone render that bypasses `data_conversion`) do you use `wxyz`. Convert exactly once, at a single boundary, and verify the convention with a **large rotation** (a near-identity quat looks correct either way). Never read a position-vector slice as a quaternion; use the orientation accessor (a dead read returns identity silently and zeroes dependent terms). Prefer **projected gravity** for uprightness — it sidesteps the convention-bug class.

**Never PD-tether the base (root DOFs 0–5).** PD targets on root DOFs hold the body at spawn height artificially and mask real balance failure; the fall detector then reads a constant "standing" while the body collapses.

**DOF indexing: resolve by joint name, never position.** Genesis orders DOFs by MJCF joint-creation order (freejoint = 0–5, actuated joints follow in hierarchy order, not a fixed offset). Build a name→index map once; never hardcode `arange(N)` or `[:, 6:N]`. `common_naming_to_robot_body_names` is the ProtoMotions-level expression — get the lists right.

**MJCF spawn — avoid double-offset.** The `pos` arg on a loaded MJCF is an additional offset on top of any position baked into the body. `set_pos`/`set_quat` move the fixed worldbody base link, not a free-floating pelvis — position via root DOFs [0:5] (`[x, y, z, euler_x, euler_y, euler_z]`, radians) at reset, not by stacking offsets.

**Reset velocity.** `set_qpos()` can inject spurious reset velocity in multi-entity scenes; decompose into explicit `set_dofs_position` + `set_dofs_velocity(zero)`. Re-run the zero-action harness after any reset-path change.

**Custom GPU code stays sync-free.** ProtoMotions owns the main step loop, but any custom MdpComponent or env extension must avoid per-step `.item()` / `.nonzero()` / `.cpu()`: pre-allocate buffers and write in-place, use boolean masks (not index gather), zero-copy state reads only.

## ProtoMotions code rules (replace rsl-rl rules)

**MdpComponent = pure tensor function.** Obs/reward/termination are pure fns + context-path bindings; Level 2 is ONNX-exportable. Keep them pure — no hidden state, no side effects — so one code path drives training, eval, render, and the exported ONNX — one code path, no divergent re-implementation (the faithfulness property).

**Reward is imitation — NEVER hand-tune it.** Imitation replaces hand-tuned reward by design. The mimic tracking `coef`/`weight` (`gt/gr/gv/gav/rh`) are inherited reference constants (verified matching `examples/experiments/mimic/mlp.py`) — do NOT sweep them for performance, and do NOT add hand-designed shaping terms (`alive`, `flat_orientation`/uprightness, `lin_vel_z`, per-joint shaping — all previously killed on this project). A flat metric is never a reason to touch a coef (whack-a-mole; diagnose the layer). Change a coef ONLY for correctness — realign to the reference recipe, re-derive for the rig's length-scale, or fix a units/reduction bug — single-variable and attributed. To change reward *shape*, swap to a proven recipe — the BeyondMimic σ-based/region-weighted tracking set (`examples/experiments/mimic/mlp_bm_l2c2.py`, **pure PPO** — the successful tracking reference), not a new α or bespoke term. (AMP/ASE adversarial-style rewards are a *different objective/agent* for style/combat; the mimic/BeyondMimic references use `PPOAgentConfig` with no discriminator — do not conflate.)

**`resolved_configs.pt` is the source of truth; resume ignores `--overrides`.** A value typed on the CLI may not be what loaded. Confirm the resolved pickle, not the experiment file, when verifying a knob.

**Actor/critic obs routing is per-network `in_keys`** (ProtoMotions @ `b93d29c`: `actor:`/`critic:` model blocks each list their obs keys — NOT an `obs_groups` dict; that is rsl-rl terminology). The proven Mimic reference is **symmetric** (actor == critic in_keys). For asymmetry, add privileged reference obs (ref pose/vel/root state) to the critic's `in_keys` only; the actor sees the deployable set. ONNX exports the actor only.

**Use the framework normalizer, not a hand-rolled one.** A hand-rolled normalizer without an ε floor divides by ~0 on constant / zero-padded dims and explodes value loss. Use the built-in `(x − mean) / (std + ε)`, updated outside `inference_mode`.

**One canonical layout end-to-end.** `env obs → policy → ONNX → inference` use one joint order. Genesis DOF order is an internal env detail — permute once at the env boundary; never let it leak into the policy or metrics.

**Env/batch sizing — don't starve advantage estimation.** Size `num_envs` / `batch_size` so each env contributes enough rollout steps (≈8–24 for locomotion); many envs at ~1 step/env collapses advantage quality. On a 4060 Ti expect ~1–2k envs.

**PPO schedule ≠ rsl-rl.** Do NOT port rsl-rl optimizer-schedule numbers (adaptive-KL `desired_kl`, LR floor, epoch mechanics). If ProtoMotions' PPO exposes an adaptive KL, re-derive from scratch and recalibrate to the action dimensionality. Always log per-dimension (max) KL to catch concentrated-gradient blowup early.

**Never two optimizers over shared trunk params.** Overlapping `Adam` instances double the effective LR and explode value loss; one optimizer with named parameter groups.
