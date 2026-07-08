# Deep-dive: Genesis backend

**Date:** 2026-07-08
**Source:** fresh clone at `third_party/ProtoMotions/` (pinned `b93d29c`) + the `.venv_wsl` environment built for this audit, on this machine (WSL2 Ubuntu, RTX 4060 Ti).

---

## 1. Version and maturity

- Installed `genesis-world==1.0.0` (`python -c "import genesis as gs; print(gs.__version__)"` → `1.0.0`), matching the version this project's tech-stack table pins.
- ProtoMotions' own docs (`nvlabs.github.io/ProtoMotions/getting_started/installation.html`) list Genesis under **"Genesis (Experimental)"**; the upstream GitHub README badges it `Genesis-untested` (vs. concrete-versioned `IsaacLab-2.3.0`/`IsaacGym-Preview_4` badges) and its implementation (`protomotions/simulator/genesis/`) is described as a **"community-contributed example"**, not a first-party-maintained backend. See the institutional-knowledge-audit doc finding #4 — this is a confirmed, reinforced risk, not new.

## 2. Quaternion convention — empirically verified

**wxyz (scalar-first), not xyzw**, at the raw Genesis entity/qpos level. Full test methodology and result are recorded in the institutional-knowledge-audit doc (finding #1): a 60°-yaw box entity constructed with `quat=(w,x,y,z)=(0.8660254, 0, 0, 0.5)` round-tripped through `entity.get_quat()` unchanged — ruling out xyzw (which would have returned the reversed `[0, 0, 0.5, 0.8660254]`). This matches Genesis's own docs (`genesis-world.readthedocs.io`: *"Quaternions in Genesis follow the (w, x, y, z) convention... 'scalar-first'/'Hamilton'"*) and ProtoMotions' `GenesisSimulatorConfig.w_last: bool = field(default=False, metadata={"help": "Quaternion format: False for wxyz (Genesis convention)."})` (`third_party/ProtoMotions/protomotions/simulator/genesis/config.py:37-39`).

**Two-layer distinction (the source of the stale-doc bug):** the raw simulator entity is wxyz, but `DataConversionMapping.sim_w_last=self.config.w_last` (`base_simulator/simulator.py:275`) drives a conversion applied once at the env boundary (`rotations.quat_from_angle_axis`-style calls pass `w_last=self.data_conversion.sim_w_last`, e.g. `genesis/simulator.py:602`) — so code reading `get_root_state().root_rot` through ProtoMotions' public API sees the **canonical/common** convention (xyzw, matching the other simulator backends), while only the Genesis-internal layer is wxyz. `CLAUDE.md`/spike-spec/`training-execution-protocols.md` collapsed this into a single wrong claim ("Genesis is xyzw-native"); `.claude/rules/genesis-protomotions-practices.md` already had it right.

## 3. DOF ordering — confirmed single canonical layout, permuted once at the env boundary

Traced the full mechanism end-to-end in the fresh clone:

1. **Canonical order lives in `KinematicInfo`**, MJCF-derived: `self._dof_names: List[str] = self.robot_config.kinematic_info.dof_names` (`base_simulator/simulator.py:150`) — the single source of truth per `clean-code.mdc`.
2. **Genesis assigns its own internal DOF indices** when it parses the MJCF (`gs.morphs.MJCF(file=asset_path)`, `genesis/simulator.py:142-148`) — Genesis's own joint-declaration order, not guaranteed to match the canonical order.
3. `_create_envs()` builds `self._genesis_dof_indices` (`genesis/simulator.py:159-170`) by walking `self._robot.joints` and collecting each joint's Genesis-internal `dof_idx_local`, filtered/ordered against `self._dof_names`.
4. `_get_sim_body_ordering()` (`genesis/simulator.py:174-190`) returns a `SimBodyOrdering(body_names=..., dof_names=...)` describing Genesis's actual internal order.
5. **The base simulator's `_finalize_setup()`** (`base_simulator/simulator.py:232-276`) consumes that `SimBodyOrdering` to build a `DataConversionMapping` with `body_convert_to_common`/`body_convert_to_sim`/`dof_convert_to_sim`/`dof_convert_to_common` permutation tensors — this is the **one place** the Genesis-internal ↔ canonical remap happens. All state getters/setters in `genesis/simulator.py` (`_get_simulator_dof_state`, `_set_simulator_env_state`, `_apply_simulator_pd_targets`, etc.) operate in Genesis's own order via `self._genesis_dof_indices`; the base class converts to/from canonical order around them.
6. **Runtime cross-check, not just a design intent:** `_verify_joint_limits()` (`base_simulator/simulator.py:569-` ) re-derives DOF limits from Genesis's own internal API (`_get_simulator_dof_limits_for_verification`, `genesis/simulator.py:377-397`) and compares them — after conversion to canonical order — against the MJCF-parsed `KinematicInfo` limits, asserting they match. This is a live, executable enforcement of the "single source of truth, permuted once" rule, not just a stated convention.

**Confirms** `CLAUDE.md`'s non-negotiable ("One canonical layout end-to-end... permute Genesis DOF order once at the env boundary; never let it leak into the policy or metrics") exactly as designed, with a concrete code trail. No correction needed to this rule.

## 4. Root DOFs (0-5) — never PD-tethered, confirmed by convention not by a runtime guard

`_set_simulator_env_state` (`genesis/simulator.py:263-287`) sets root position/rotation via `set_pos`/`set_quat`, and root linear/angular velocity via `set_dofs_velocity` on **hardcoded indices `[0,1,2]`/`[3,4,5]`** — i.e. root DOFs are addressed by fixed slice, consistent with `CLAUDE.md`'s rule that root DOFs 0-5 are the free-floating base and must never be PD-controlled. `_apply_simulator_pd_targets`/`_apply_simulator_torques` only ever act on `self._genesis_dof_indices` (the actuated joint set, built by filtering `self._dof_names`, which — per `Soma23RobotConfig`'s `control_info`, not inspected torque-path-side in this pass but consistent with the deep-dive-protomotions doc's agent findings — excludes the root). This is convention-enforced by construction (root indices are never included in `_genesis_dof_indices` because they're not named DOFs in `KinematicInfo.dof_names`), not by an explicit runtime assertion in this file.

## 5. Headless render — OSMesa fails on this machine, confirmed and root-caused

Already fully documented in the institutional-knowledge-audit doc (findings #15, #16); summarized here for the Genesis-specific record:

- **GPU/CUDA backend:** works, but required a WSL2-specific fix. `gs.init(backend=gs.gpu)` initially failed (`libcuda.so lib not found` inside Genesis's `quadrants` GPU-compute dependency) because WSL2's `/usr/lib/wsl/lib/` ships `libcuda.so`/`libcuda.so.1`/`libcuda.so.1.1` as separate physical files (no unversioned symlink registered with `ldconfig`), even though `nvidia-smi`/`torch.cuda.is_available()` work fine via the versioned name. Fixed with `export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH` (no root needed), persisted in `.venv_wsl/bin/activate`. Verified: `gs.init(backend=gs.gpu)` → `Running on [NVIDIA GeForce RTX 4060 Ti] with backend gs.cuda`.
- **CPU backend:** works out of the box, no fix needed.
- **Offscreen (OSMesa) camera render:** fails with an `AssertionError` inside Genesis's vendored `pyrender` fork (`genesis/ext/pyrender/offscreen.py`) on the software-rendering/no-framebuffer path, even with `PYOPENGL_PLATFORM=osmesa` set and the physics backend otherwise healthy. This is the exact contingency the spike spec already named (MuJoCo as the visual-oracle fallback for rendering only) — confirmed as load-bearing on this machine, not speculative. The physics/CUDA scene-build and stepping path itself is unaffected; only Genesis's own camera-render code path fails.

## 6. Relationship to `torch==2.5.0`

- Project/ProtoMotions both hard-pin `torch==2.5.0`; `requirements/genesis.txt` was missing this pin until corrected during environment setup (institutional-knowledge-audit finding #12) — now fixed, verified working (`torch-2.5.0+cu124`, `torch.cuda.is_available()==True`, CUDA 12.4).
- `genesis-world==1.0.0` itself declares a **soft** minimum of `torch>=2.8` (`genesis/__init__.py`: `_IS_OLD_TORCH = tuple(map(int, torch.__version__.split(".")[:2])) < (2, 8)` → `warn(...)`, not a hard failure). Running at `torch==2.5.0` produces a `UserWarning` on every `import genesis` but did not prevent a working CPU or GPU scene build, DOF-limit verification pass, or kinematic stepping in this session. This is a real, primary-source-confirmed tension (institutional-knowledge-audit finding #13) — flagged, not resolved, since bumping `torch` is a stack-wide decision outside this audit's mandate.

## Summary

| Question | Answer | Evidence |
|---|---|---|
| Version | `genesis-world==1.0.0` | live install |
| Maturity | Experimental / community-contributed / upstream-badged "untested" | ProtoMotions docs + GitHub README |
| Quaternion (raw entity) | wxyz (scalar-first) | empirical 60°-yaw test + vendor docs + `config.py:37-39` |
| Quaternion (canonical/public API) | xyzw, converted once at env boundary | `DataConversionMapping.sim_w_last`, `base_simulator/simulator.py:270-276` |
| DOF ordering | Genesis-internal order permuted to canonical `KinematicInfo` order once, runtime-verified | `_finalize_setup`, `_verify_joint_limits`, §3 above |
| Root DOFs (0-5) | Addressed by fixed slice for free-floating base state only, never PD-targeted | `genesis/simulator.py:263-287,401-` |
| Headless GPU physics | Works (after `LD_LIBRARY_PATH` WSL2 fix) | audit finding #15 |
| Headless OSMesa render | Fails (Genesis's own `pyrender` fork) | audit finding #16 |
| torch compatibility | Hard-pinned `2.5.0` works; Genesis itself soft-wants `>=2.8` | audit findings #12, #13 |
