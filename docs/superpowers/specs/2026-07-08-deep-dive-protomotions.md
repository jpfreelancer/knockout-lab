# Deep-dive: ProtoMotions framework

**Date:** 2026-07-08
**Source:** fresh clone at `third_party/ProtoMotions/`, originally pinned at commit `b93d29c` (confirmed via `git log -1`: "Fix MaskedMimic full eval config", 2026-05-02) at the time this doc was written; subsequently bumped to `d85bc21` (see the institutional-knowledge-audit doc §3/§17 and the pin-freshness decision in `CLAUDE.md`) — the findings below concern framework architecture unaffected by that bump.

---

## 1. Package layout

```
third_party/ProtoMotions/protomotions/
  agents/            RL algorithm implementations (see §2)
  components/        motion_lib.py, pose_lib.py, scene_lib.py, terrains/
  data/              MJCF/USD assets, pretrained checkpoints, motion .pt files
  envs/              env/obs/reward/termination/control — the MdpComponent system (see §3)
  robot_configs/     per-robot config classes (soma23, g1, h1_2, smpl, smplx, amp, rigv1) + factory.py
  simulator/         simulator abstraction: base_simulator/, genesis/, isaacgym/, isaaclab/, mujoco/, newton/
  inference_agent.py, train_agent.py, train_slurm.py
```

`examples/experiments/` holds runnable experiment configs (the Mimic/BeyondMimic references live here, §4). This matches `README.md`'s project-structure description of ProtoMotions ownership.

## 2. Agent hierarchy — confirmed, with one nuance CLAUDE.md doesn't state

```
protomotions/agents/
  base_agent/   BaseAgent — rollout collection, checkpointing, eval, distributed training (Lightning Fabric)
  ppo/          PPO(BaseAgent) — the core on-policy algorithm
  amp/          AMP(PPO) — adds a discriminator + style reward
  ase/          (not read in depth this pass — builds on AMP's discriminator infra)
  mimic/        agent_add.py: MimicADD(AMP) — an adversarial-distribution-matching Mimic variant
  masked_mimic/ MaskedMimic — distillation agent
```

**Confirmed:** `CLAUDE.md`'s stated hierarchy (`BaseAgent → PPO → AMP → ASE`, `Mimic`, `MaskedMimic`) is directionally correct, but **there is no standalone `Mimic(PPO)` class** — the only concrete "Mimic" *agent* class in the codebase is `MimicADD(AMP)` (`protomotions/agents/mimic/agent_add.py`), which extends AMP's discriminator machinery for an adversarial-distribution-matching variant of Mimic tracking.

**Resolves a real ambiguity, does not contradict CLAUDE.md's non-negotiable:** CLAUDE.md's reward rule states *"the mimic/BeyondMimic references use `PPOAgentConfig`, no discriminator."* Confirmed directly: `examples/experiments/mimic/mlp.py` and `mlp_bm_l2c2.py` (the two reference configs CLAUDE.md cites by name) both `from protomotions.agents.ppo.config import PPOAgentConfig` and build a `PPOAgentConfig(...)` — **plain PPO, no discriminator, no `MimicADD`/AMP involvement.** So "Mimic" in this codebase is not one agent class; it's an *environment/reward configuration pattern* (mimic tracking reward components + `MimicControlConfig` + `MimicMotionManagerConfig`) that can be trained under either plain `PPOAgentConfig` (the reference recipe) or under the separate `MimicADD(AMP)` agent class for an adversarial variant. The project's non-negotiable rule is about the former and is verified correct as written.

## 3. `MdpComponent` — confirmed pure-tensor-function architecture

`protomotions/envs/mdp_component.py` docstring confirms exactly what `.claude/rules/genesis-protomotions-practices.md` states: `MdpComponent` binds a **pure tensor `compute_func`** (documented as "Level 2, exportable") to `dynamic_vars` (runtime `FieldPath` bindings resolved from `EnvContext`) and `static_params` (fixed scalars/tensors). At ONNX export time, `dynamic_vars` become named ONNX inputs via `get_bindings_dict()`. This is the mechanism behind the "one code path drives training, eval, render, and the exported ONNX" faithfulness property CLAUDE.md/the rules describe. **Confirmed, no correction needed.**

`env_config()` in both reference experiments builds `observation_components`, `termination_components`, and `reward_components` as dicts of `MdpComponent`s (via factory helpers like `mimic_tracking_rewards_factory`, `action_smoothness_factory`) — matching the described architecture exactly.

## 4. Mimic / BeyondMimic reference reward coefficients — ground truth for the "never hand-tune" rule

Both files read in full at the pinned commit; **verbatim, current values:**

### `examples/experiments/mimic/mlp.py` (plain Mimic reference)

| Component | Weight | Coef |
|---|---|---|
| `gt` (global translation) | 0.5 | -25.0 |
| `gr` (global rotation) | 0.3 | -5.0 |
| `gv` (global velocity) | 0.1 | -0.5 |
| `gav` (global angular velocity) | 0.2 | -0.1 |
| `rh` (root height) | 0.2 | -100.0 |
| `action_smoothness` | -0.02 | — |
| `pow_rew` | -1e-5 (min -0.5) | — |
| `contact_match_rew` | -0.1 (zero during grace period) | — |

Agent: `PPOAgentConfig`, actor LR `2e-5`, critic LR `1e-4`, `actor_logstd=-2.9`, both actor and critic `in_keys=["max_coords_obs", "mimic_target_poses", "previous_actions"]` (**symmetric** — confirms `.claude/rules/genesis-protomotions-practices.md`'s "the proven Mimic reference is symmetric" claim exactly). Termination: `tracking_error` threshold `0.5`. `max_episode_length=1000`.

### `examples/experiments/mimic/mlp_bm_l2c2.py` (BeyondMimic reference — the "successful tracking reference" CLAUDE.md points to for reward-*shape* changes)

σ-based, region-weighted, heading-invariant (global-anchor + relative-body tracking, no motion realignment):

| Component | Weight | σ | Region-weighted |
|---|---|---|---|
| `global_anchor_ori` | 0.5 | 0.4 | — |
| `relative_body_pos` | 1.0 | 0.3 | yes |
| `relative_body_ori` | 1.0 | 0.4 | yes |
| `body_lin_vel` | 1.0 | 1.0 | yes |
| `body_ang_vel` | 1.0 | 3.14 | yes |
| `action_rate` | -0.1 | — | — |
| `limits_dof_pos` (soft joint-limit penalty) | -10.0 | — | — |

Agent: `PPOAgentConfig`, actor/critic **asymmetric** `in_keys` (actor sees noisy reduced-coords + L2C2 clean counterparts; critic sees full `max_coords_obs` — privileged critic obs, matching the rule's "add privileged reference obs to the critic's `in_keys` only" guidance exactly). Adds `L2C2Config` (Lipschitz-continuity regularization against sensor noise, Kobayashi 2022), `AdaptiveLRConfig(enabled=False)`, `num_mini_epochs=2`, domain randomization (action noise, friction, CoM, push). Termination: `anchor_height_error` threshold `0.25`. This is a substantially more sophisticated recipe than plain `mlp.py` — confirms CLAUDE.md's framing that swapping to this recipe is a reward-*shape* change, not a coefficient tweak.

**No hand-tuning claim has been touched by this deep-dive** — the values above are read-only ground truth for future correctness checks (per CLAUDE.md's rule that coefficients may only change to realign to these references, never for performance).

## 5. `in_keys` routing — confirmed

`.claude/rules/genesis-protomotions-practices.md`'s claim ("`actor:`/`critic:` model blocks each list their obs keys — NOT an `obs_groups` dict") is confirmed directly in both reference files: `PPOActorConfig(..., in_keys=[...])` and the separate `critic_config = MLPWithConcatConfig(..., in_keys=[...])` are independent top-level fields, not a shared `obs_groups` structure. **Confirmed, no correction needed.**

## 6. Robot registration

`protomotions/robot_configs/factory.py`'s `robot_config(robot_name, **updates)` factory function dispatches on a string name (`smpl`, `smplx`, `amp`, `g1`, `h1_2`, `soma23`, `rigv1`) to import and instantiate the matching `RobotConfig` subclass. `soma23` is a first-class registered robot in the pinned checkout, confirming README's claim that the rig "ships inside the vendored ProtoMotions checkout" needs no extra registration work on this project's part beyond referencing `--robot-name soma23`.

## 7. Simulator abstraction

`protomotions/simulator/` has one subpackage per backend (`base_simulator`, `genesis`, `isaacgym`, `isaaclab`, `mujoco`, `newton`) — confirms the "Multi-Backend" architecture claim and the "custom simulator = implement `base_simulator`'s API" extension point the GitHub README describes. Genesis-specific findings are in the dedicated Genesis deep-dive doc.
