# Clean Code

## Naming
- Names say what, not how. `build_pd_gains()` not `compute_kp_kv_from_gear()`.
- Booleans start with `is_`, `has_`, or an auxiliary verb: `is_terminal`, `has_contact`.
- UPPER_SNAKE only for module-level API contracts (e.g. `OBS_DIM`). Internal implementation constants use a leading underscore.
- Never abbreviate unless the abbreviation is the domain term (`kp`, `kv`, `dof`, `obs`).

## Single source of truth — import, never redefine
Every constant, default, and derived value has exactly one home. The robot config, custom MdpComponents, the converter, and any tool import from it; they never redefine a local copy.

| What | Home |
|---|---|
| Rig physical truth (joint count/order, limits, geometry, default pose) | the **MJCF** — the one rig source; `KinematicInfo` is extracted from it, never hand-restated |
| PD gains / damping / effort | `control_info` in the ProtoMotions robot config (derived from the MJCF) |
| Runtime hyperparams (`action_scale`, env/batch counts, …) | ProtoMotions experiment file → **`resolved_configs.pt`** is the resolved truth |
| Obs / reward / termination layout | `MdpComponent` definitions (pure tensor fns) — never hardcode a slice |
| Motion clips | `MotionLib` `.pt` built by the converter — never re-read raw FBX/CSV downstream |

**Consequences:**
- Change a joint limit or rest pose → edit the MJCF only.
- Change a PD gain → edit `control_info` only.
- Change a training default → edit the experiment file only, then confirm it landed in `resolved_configs.pt` (resume ignores `--overrides`).
- A tool with a local `action_scale = 0.25` or a hardcoded obs slice is wrong.

## Functions
- One responsibility. If you need "and" to describe it, split it.
- Max ~30 lines of body. Longer → extract a named helper; the name is the comment.
- Arguments ≤4. Beyond that, pass a dataclass or dict.
- No boolean flag arguments (`do_thing(reset=True)`). Use two functions or an enum.

## Structure
- Caller reads top-to-bottom: public API first, helpers below.
- No side-effects in constructors beyond initializing `self`. Expensive work (scene build, file I/O) goes in an explicit `setup()` / `_init_*()`.
- Module-level code only defines constants and imports. No logic at import time.

## Comments
- Default: no comment. Well-named code explains itself.
- Comment only the WHY: a hidden constraint, a workaround for a specific bug, a non-obvious invariant. One line max.
- Never comment what the code does — it duplicates and rots.
- Never leave TODO in committed code. Open an issue or fix it now.

## Error handling
- Validate only at boundaries (user input, file I/O, external APIs). Trust internal code.
- Prefer hard assertions (`assert`, `raise`) over silent fallbacks inside the training loop. A clear crash beats a silent wrong result.
- Error messages include the offending value: `f"spawn_z {z:.4f} ≠ expected {z0:.4f}"`.

## Don't
- No magic numbers inline. Every numeric literal that is not 0, 1, or an index belongs in a named constant — in the MJCF, the robot config, or the experiment file.
- No copy-paste code. Three similar lines trigger an extraction.
- No dead code committed. Remove it; git history is the undo.
- No `print()` in library code. Use the caller's logger or a module-level `_log`.
