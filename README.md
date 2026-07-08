# Knockout Lab — RL Training Pipeline (SOMA-stack restart)

Knockout Lab is a humanoid fighting-game policy whose moves are *genuinely learned* through reinforcement learning, not scripted animation (see `docs/knockout-lab-prd.md` for the full product vision).

This repository is a **clean restart** of the training-pipeline codebase to adopt a new motion-supply front end. It carries over the project's process discipline and institutional knowledge (rules, lessons, eval-gate catalog) but contains **no ported implementation code** — the SOMA-based pipeline is rebuilt fresh. See `CLAUDE.md` §"Current state" for why, and `docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md` for the spike currently validating the approach.

---

## Tech stack

| Layer | Technology | Notes |
|---|---|---|
| Training / eval framework | **ProtoMotions**, pinned `d85bc21` | Pristine upstream, vendored at `third_party/ProtoMotions/` (gitignored) — zero in-place edits; all extensions wired through `_target_` / `MdpComponent` / a documented runtime shim in `knockout/protomotions_ext/`. Bumped from the original `b93d29c` pin — see `docs/superpowers/specs/2026-07-08-institutional-knowledge-audit.md` §3 for why. |
| Physics simulator (training + eval) | **Genesis** `genesis-world==1.0.0`, `torch==2.5.0` | The only backend gates run against. |
| FK oracle (kinematics only) | **MuJoCo** `mujoco>=3.0` | Never a stand-in for the training backend. |
| Rig | `soma23` (23-body reduction of the SOMA canonical humanoid) | Ships **inside** the vendored ProtoMotions checkout — not authored in this repo. |
| Motion data | **BONES-SEED** mocap corpus | Topology-matched to `soma23` by construction; ingested via ProtoMotions' own `convert_soma23_to_proto.py` — no retargeting stage. |
| Policy export | ONNX | Actor-only, obs baked in. |

## Architecture

```
BONES-SEED raw clip (SOMASkeleton77)
   └─ convert_soma23_to_proto.py   → MotionLib .pt (77→23 subselect + y-up→z-up)
        └─ train (ProtoMotions on Genesis, soma23 rig)   → checkpoint
             └─ eval gate ladder (knockout/eval/)          → GO / NO-GO before any full run
             └─ visual gate                                → tracking quality + representative render
                  └─ export ONNX (actor only, obs baked in)
```

Because `soma23` is a strict subset of the `SOMASkeleton77` source, the data step is a deterministic **subselection + coordinate conversion**, not a cross-topology retarget — the failure class (reflection/handedness/foot-slide bugs) that a prior Mixamo-based pipeline struggled with doesn't apply here by construction. See the spike spec (§2, §8) for the full reasoning.

## Project structure

```
.claude/rules/, .cursor/rules/   Process rules: clean-code, post-run-analysis, Genesis/ProtoMotions
                                  practices, pre-run gate ladder. Backend/process-agnostic; carried
                                  over unchanged from the prior project.
CLAUDE.md                        Operating contract — read this first.
docs/
  knockout-lab-prd.md            Product requirements (game design, not pipeline).
  lessons-learned.md             Generic, project-agnostic RL-training lessons.
  eval-gates-catalog.md          Every eval gate from the prior project: name, purpose, pass
                                  signal, and pitfall notes — reference when rebuilding a gate.
  run-ledger.md                  Fresh run history starts here.
  superpowers/specs/, plans/     Brainstormed designs and implementation plans.
knockout/
  eval/                          Eval-gate library (to be rebuilt against soma23).
  envs/                          Custom reward/obs/termination MdpComponents.
  protomotions_ext/              ProtoMotions extension points (Genesis simulator, PPO
                                  diagnostics, robot registration) — no edits under third_party/.
configs/
  robot/                         Repo-owned robot config (control_info / PD gains).
  experiment/, sim/               ProtoMotions experiment + sim configs.
motion/
  convert/                       Wrapper/CLI around ProtoMotions' soma23 converter.
  author/                        Hand-authored stances (e.g. a guard pose), if needed.
  processed/                     Packaged MotionLib .pt outputs (gitignored).
tests/eval/                      Tests for the eval-gate library.
tools/eval/                      Thin CLIs over knockout/eval/.
game/, deployment/                Reserved for the game server / client integration (empty for now).
third_party/                     Vendored ProtoMotions (gitignored, pinned commit — see CLAUDE.md).
```

## Setup

```bash
# 1. Clone ProtoMotions at the pinned commit into third_party/ (see CLAUDE.md for the exact pin)
git clone https://github.com/NVlabs/ProtoMotions third_party/ProtoMotions
git -C third_party/ProtoMotions checkout d85bc21

# 2. Environment (WSL2/Ubuntu)
python -m venv .venv_wsl && source .venv_wsl/bin/activate

# 3. Genesis backend — pinned in requirements/genesis.txt
pip install -r requirements/genesis.txt

# 4. ProtoMotions (editable, from the vendored checkout)
pip install -e third_party/ProtoMotions

# 5. Our package + dev tools
pip install -e .
pip install -r requirements/dev.txt
```

Headless render on WSL2: `export PYOPENGL_PLATFORM=osmesa` before any Genesis scene build (`MUJOCO_GL=osmesa` for MuJoCo offscreen — EGL fails on this WSL2 setup). Genesis's own OSMesa offscreen camera render still fails on WSL2 even with this set (a known contingency — fall back to the MuJoCo visual oracle for rendering only; physics is unaffected).

GPU backend on WSL2: `gs.init(backend=gs.gpu)` fails with `libcuda.so lib not found` unless `export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH` is set (WSL2 ships `libcuda.so`/`libcuda.so.1` as separate files with no unversioned `ldconfig` entry). No `sudo` needed; persist this in `.venv_wsl/bin/activate`.

## Current status

This repo is scaffolding only — see `CLAUDE.md` §"Current state" for the active plan. The immediate next step is executing the SOMA-stack spike's gate ladder (`docs/superpowers/specs/2026-07-07-soma-stack-spike-design.md`) on this checkout: a Genesis kinematic replay of a BONES-SEED clip on `soma23`, an integration-cost assessment of the ProtoMotions pin, and a data-fit/license check — before any `soma23` robot config or eval gate is rebuilt.

## Conventions

- **Gates eliminate obvious failure; they do not predict success.** "Green" means no obvious failure found — see `.claude/rules/training-execution-protocols.md`.
- **Single source of truth per fact:** rig physical truth → the `soma23` MJCF (in the vendored ProtoMotions checkout); PD gains → `control_info`; runtime hyperparams → the experiment file → `resolved_configs.pt`; obs/reward/termination → `MdpComponent`s; motion → `MotionLib .pt`. See `.claude/rules/clean-code.md`.
- **No reward hand-tuning.** Imitation replaces hand-tuned reward by design — see `CLAUDE.md` §"Technical non-negotiables".
