# Stand Short Probe idle_hands_on_back v1 Implementation Plan

> **Archived (2026-07-16).** Superseded work — see `docs/run-ledger.md` and active docs in `docs/superpowers/README.md`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Launch plain-Mimic stand short probe `stand_short_probe_idle_hands_on_back_v1` on the upright admitted clip (`idle_hands_on_back_start_001__A268_M`), then run the post-training gate ladder (training-quality → det eval → visual → reference-centered margin) and close with a ledger row comparing margin basin to v2 obese_idle.

**Architecture:** Single-variable retrain — only `--stand-motion` changes vs v2. Pre-flight re-verifies probe artifacts + obs-faithfulness; launcher preflight enforces provenance/admission; post-launch asserts `resolved_configs.pt` epoch math; post-training tools write under `runs/eval/stand_short_probe_idle_hands_on_back_v1/`. No reward/recipe/vendor edits. STOP after ledger + margin read — do not open training-distribution spec in this plan.

**Tech Stack:** ProtoMotions `@ d85bc21`, Genesis, PyTorch 2.5, plain Mimic (`examples/experiments/mimic/mlp.py`). Venv: `source .venv_wsl/bin/activate`. GPU: `LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH`. Headless render: `PYOPENGL_PLATFORM=osmesa` / `MUJOCO_GL=osmesa`.

**Spec:** `docs/superpowers/specs/2026-07-13-stand-short-probe-idle-hands-on-back-v1-design.md`

**Control run:** `stand_short_probe_idle_loop_v2` (obese_idle, ≈16.9° lean) — margin v3 table in `docs/run-ledger.md` Decisions.

**Locked constants (do not change in this plan):**

```python
RUN_ID = "stand_short_probe_idle_hands_on_back_v1"
STAND_MOTION = "runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt"
SHORT_PROBE_EPOCHS = 500
NUM_ENVS = 1024
NUM_STEPS = 32
BATCH_SIZE = 16384
TRAINING_MAX_STEPS = 500 * 1024 * 32  # 16_384_000
EVAL_METRICS_EVERY = 50
GT_ERROR_MAX_M = 0.45
```

---

## File structure

| Path | Responsibility |
|---|---|
| `runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt` | Pre-built admitted probe clip (Task 1 verifies) |
| `tools/train/launch_stand_short_probe.py` | Launch + preflight + symlink to `runs/` |
| `configs/experiment/mimic_stand.py` | `SHORT_PROBE_EPOCHS`, overrides — **read-only verify** |
| `tools/eval/check_obs.py` | Obs-faithfulness pre-flight |
| `tools/eval/check_training_quality.py` | Advisory TB gate post-run |
| `tools/eval/eval_checkpoint.py` | Deterministic eval |
| `tools/eval/render_policy.py` | Policy visual |
| `tools/eval/eval_margin.py` | Reference-centered margin report |
| `docs/run-ledger.md` | New training row + Decisions (Task 8) |

**Out of scope:** training-distribution changes, reward coefs, metadata pipeline, Phase 2 claim, updating `DEFAULT_MARGIN_CHECKPOINT` in code (pass `--checkpoint` explicitly).

---

### Task 1: Pre-flight — verify probe clip + obs-faithfulness

**Files:** (read-only verification; no code edits)

- [ ] **Step 1: Confirm probe clip artifacts exist and admission is green**

```bash
source .venv_wsl/bin/activate
cd /home/annguyen/src/knockout-lab-v2
ls -la runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt
cat runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt.provenance.json
```

Expected:
- `admission_passed: true`
- `correction_algo` contains `left_x_sign_v1+subset_v1`
- `source_digest` = `56791532a8a6919a404ef8b146d23549ab33771ae115c538183909730b22b407` (corrected mini digest)

- [ ] **Step 2: Confirm clip identity and upright lean on the subset**

```bash
python -m tools.eval.check_clip_root_lean \
  --motion-file runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt \
  --motion-id 0 \
  --frames 0,89,177
```

Expected: `idle_hands_on_back_start_001__A268_M`, frame-0 lean ≈ **3.3°** (not ≈16.9°).

- [ ] **Step 3: Run obs-faithfulness on Genesis (hard stop)**

```bash
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
python -m tools.eval.check_obs --device cuda
```

Expected: all checks `PASS`, exit 0. If any FAIL → **STOP** (do not launch training).

- [ ] **Step 4: Verify experiment module constants unchanged vs v2**

```bash
python3 - <<'PY'
from configs.experiment import mimic_stand as exp
assert exp.SHORT_PROBE_EPOCHS == 500
assert exp.EVAL_METRICS_EVERY == 50
assert exp.GATE_PROFILE == "stand_readiness_v1"
assert exp.training_max_steps_for_epochs(500, 1024, 32, 1) == 16_384_000
print("mimic_stand constants OK")
PY
```

Expected: `mimic_stand constants OK`. If any assert fails → **STOP** (would violate single-variable discipline).

---

### Task 2: Launch training (500 epochs)

**Files:** (artifacts only under `runs/stand_short_probe_idle_hands_on_back_v1/`)

- [ ] **Step 1: Launch the short probe**

```bash
source .venv_wsl/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
cd /home/annguyen/src/knockout-lab-v2

python tools/train/launch_stand_short_probe.py \
  --stand-motion runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt \
  --experiment-name stand_short_probe_idle_hands_on_back_v1 \
  --num-envs 1024 \
  --num-steps 32 \
  --batch-size 16384
```

Expected: training completes without crash; `runs/stand_short_probe_idle_hands_on_back_v1/last.ckpt` exists; TensorBoard events under `runs/stand_short_probe_idle_hands_on_back_v1/lightning_logs/`.

If OOM or crash → **STOP**, record partial artifacts, do not proceed to post-training gates.

- [ ] **Step 2: Assert config-wired (epoch math + motion digest)**

```bash
python3 - <<'PY'
import torch
from pathlib import Path
from knockout.motion.provenance import sha256_of_file

run_dir = Path("runs/stand_short_probe_idle_hands_on_back_v1")
resolved = run_dir / "resolved_configs.pt"
assert resolved.is_file(), f"missing {resolved}"

cfg = torch.load(resolved, weights_only=False)
agent = cfg.get("agent") or cfg.get("agent_config")
assert agent.num_steps == 32, agent.num_steps
assert agent.training_max_steps == 16_384_000, agent.training_max_steps
assert agent.evaluator.eval_metrics_every == 50, agent.evaluator.eval_metrics_every

epochs = agent.training_max_steps // 1024 // agent.num_steps
assert epochs == 500, f"epochs={epochs}"

motion_sha = (run_dir / "stand_motion.sha256").read_text().strip()
stand_motion = "runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt"
assert motion_sha == sha256_of_file(stand_motion), "stand_motion digest mismatch"

print(f"config-wired OK: epochs={epochs} training_max_steps={agent.training_max_steps}")
PY
```

Expected: `config-wired OK: epochs=500 training_max_steps=16384000`. If mismatch → **STOP** before interpreting metrics.

---

### Task 3: Post-training — training-quality gate (advisory)

**Files:** `runs/eval/stand_short_probe_idle_hands_on_back_v1/training_quality.json`

- [ ] **Step 1: Run advisory training-quality (TB only — det eval comes next)**

```bash
source .venv_wsl/bin/activate
cd /home/annguyen/src/knockout-lab-v2

python -m tools.eval.check_training_quality \
  --run-dir runs/stand_short_probe_idle_hands_on_back_v1
```

Expected: exit 0 (advisory); writes `runs/eval/stand_short_probe_idle_hands_on_back_v1/training_quality.json`; prints per-check PASS/FAIL.

- [ ] **Step 2: Record TB slope (working notes for ledger)**

Read TensorBoard or the training-quality JSON and note:
- `eval/gt_error/mean` trajectory (did it cliff like v2 ≈epochs 170–200?)
- `eval/success_rate` first epoch it hits 1.0
- `info/episode_length` peak
- `critic/explained_variance` — if it collapses post-solve, note v2 precedent (not blocking alone)

Do not block on advisory EV FAIL if tracking later passes (v2 lesson).

---

### Task 4: Deterministic checkpoint eval

**Files:** `runs/eval/stand_short_probe_idle_hands_on_back_v1/deterministic_eval.json`

- [ ] **Step 1: Run deterministic eval**

```bash
source .venv_wsl/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
cd /home/annguyen/src/knockout-lab-v2

python -m tools.eval.eval_checkpoint \
  --checkpoint runs/stand_short_probe_idle_hands_on_back_v1/last.ckpt \
  --simulator genesis \
  --motion-file runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt
```

Expected: writes `runs/eval/stand_short_probe_idle_hands_on_back_v1/deterministic_eval.json`.

- [ ] **Step 2: Assert minimum pass bar**

```bash
python3 - <<'PY'
import json
r = json.load(open("runs/eval/stand_short_probe_idle_hands_on_back_v1/deterministic_eval.json"))
gt = r["evaluation_log"]["eval/gt_error/mean"]
sr = r["evaluation_log"]["eval/success_rate"]
print(f"gt_error={gt:.4f} success_rate={sr}")
assert gt <= 0.45, f"gt_error {gt} > 0.45"
assert sr == 1.0, f"success_rate {sr} != 1.0"
print("det-eval PASS")
PY
```

Expected: `det-eval PASS`. If FAIL → **STOP** before visual/margin; record FAIL verdict in ledger (still write ledger row with FAIL verdict per training-execution-protocols).

- [ ] **Step 3: Re-run training-quality with det eval attached**

```bash
python -m tools.eval.check_training_quality \
  --run-dir runs/stand_short_probe_idle_hands_on_back_v1 \
  --deterministic-eval runs/eval/stand_short_probe_idle_hands_on_back_v1/deterministic_eval.json
```

Expected: updated `training_quality.json` with det-eval cross-check.

---

### Task 5: Policy visual gate (human STOP)

**Files:** `runs/eval/stand_short_probe_idle_hands_on_back_v1/visual/{front,side}.mp4`

- [ ] **Step 1: Render deterministic policy visual**

```bash
source .venv_wsl/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
export PYOPENGL_PLATFORM=osmesa
export MUJOCO_GL=osmesa
cd /home/annguyen/src/knockout-lab-v2

python -m tools.eval.render_policy \
  --checkpoint runs/stand_short_probe_idle_hands_on_back_v1/last.ckpt \
  --simulator genesis \
  --motion-file runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt
```

Expected: `runs/eval/stand_short_probe_idle_hands_on_back_v1/visual/front.mp4` and `side.mp4`.

- [ ] **Step 2: Human visual gate (STOP if FAIL)**

Human checklist:
1. Upright torso (not crouched/leaned like obese_idle v1 visual)
2. No plank topple
3. Arms-on-back acceptable (user waived)
4. Feet planted plausibly

If visual FAIL → **STOP**; record FAIL in ledger; skip margin eval (policy not deployable).

---

### Task 6: Reference-centered margin eval + v2 comparison

**Files:** `runs/eval/stand_short_probe_idle_hands_on_back_v1/margin/margin_report.json`

**Prerequisite:** Task 4 det-eval PASS and Task 5 visual PASS.

- [ ] **Step 1: Run margin eval with worst-condition visual**

```bash
source .venv_wsl/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
export PYOPENGL_PLATFORM=osmesa
export MUJOCO_GL=osmesa
cd /home/annguyen/src/knockout-lab-v2

python -m tools.eval.eval_margin \
  --checkpoint runs/stand_short_probe_idle_hands_on_back_v1/last.ckpt \
  --motion-file runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt \
  --render-worst
```

Expected:
- `runs/eval/stand_short_probe_idle_hands_on_back_v1/margin/margin_report.json`
- `kick_frame == "reference_body"`
- Clean (δ=0) `gt_error` ≈ det-eval value (not ≫0.45)
- Clean `pg_horizontal_after_kick` ≈ **0.05–0.06** (upright), not ≈0.29

- [ ] **Step 2: Print recovery table + side-by-side with v2**

```bash
python3 - <<'PY'
import json
from pathlib import Path

def load_report(path):
    r = json.load(open(path))
    rows = []
    clean_gt = r["clean"].get("eval/gt_error/mean")
    clean_pg = r["clean"].get("pg_horizontal_after_kick")
    for c in r["conditions"]:
        m = c["metrics"]
        rows.append({
            "name": c["name"],
            "gt": m.get("eval/gt_error/mean"),
            "success": m.get("eval/success_rate"),
            "delta": c["delta_gt_error_vs_clean"],
            "pg": c.get("pg_horizontal_after_kick"),
        })
    return r["kick_frame"], clean_gt, clean_pg, rows, r.get("worst_condition")

v3_path = Path("runs/eval/stand_short_probe_idle_hands_on_back_v1/margin/margin_report.json")
v2_path = Path("runs/eval/stand_short_probe_idle_loop_v2/margin/margin_report.json")

for label, path in [("v3 hands_on_back", v3_path), ("v2 obese_idle", v2_path)]:
    if not path.is_file():
        print(f"\n=== {label}: MISSING {path} ===")
        continue
    frame, clean_gt, clean_pg, rows, worst = load_report(path)
    print(f"\n=== {label} kick_frame={frame} ===")
    print(f"  clean gt={clean_gt:.4f} pg={clean_pg:.4f} worst={worst}")
    for row in rows:
        print(f"  {row['name']:>10} gt={row['gt']:.3f} success={row['success']} "
              f"delta={row['delta']:.3f} pg={row['pg']:.4f}")

# Tripwire read for training-distribution spec
v3 = json.load(open(v3_path))
fails_at_5 = []
for c in v3["conditions"]:
    if abs(c["amplitude_deg"]) == 5.0:
        m = c["metrics"]
        if m.get("eval/success_rate", 0) == 0 or m.get("eval/gt_error/mean", 9) > 0.45:
            fails_at_5.append(c["name"])
print(f"\n±5° failures (v3): {fails_at_5 or 'none'}")
print("→ If any ±5° fail: training-distribution spec warranted (per design).")
PY
```

- [ ] **Step 3: Human margin read (STOP)**

Answer in working notes (feeds ledger):
1. Is recovery at ±5° roll/pitch symmetric and successful vs v2 obese_idle table?
2. Is basin wider? (especially roll_-5 which failed on v2 at gt≈1.25 m)
3. **Training-distribution spec triggered?** yes if any ±5° still fails with success 0 or gt ≫0.45 m on upright reference.
4. **Phase 2 stand exit claimed?** **No** unless margin read is clearly healthy on all ±5°/±10° — default **unclaimed**.

---

### Task 7: Ledger row + Decisions (STOP)

**Files:**
- Modify: `docs/run-ledger.md`

- [ ] **Step 1: Append ledger table row**

Add row for `stand_short_probe_idle_hands_on_back_v1` with:
- **Change:** single-variable clip swap to `idle_hands_on_back_start_001__A268_M` via `runs/stand_probe/idle_hands_on_back_v1/stand_motion.pt`; same plain Mimic recipe/epochs/backend as v2
- **Key result:** epoch count, det-eval gt_error/success, training-quality highlights, margin worst condition, clean pg
- **Verdict:** PASS / PARTIAL PASS / FAIL (same bar as v2: det ≤0.45 m, success 1.0, visual upright)

Use `≈` not `~` in markdown.

- [ ] **Step 2: Append Decisions block**

Must include:
- Single-variable discipline confirmed (`resolved_configs.pt` epoch assert)
- Comparison to v2 obese_idle (tracking + margin basin side-by-side)
- Whether clip swap fixed margin asymmetry (hypothesis test result)
- Training-distribution spec triggered? yes/no
- Phase 2 stand exit: unclaimed unless margin clearly passes stretch criteria
- `_start` loop seam: note if in-run eval showed clip-boundary spikes

- [ ] **Step 3: Commit docs**

```bash
git add docs/run-ledger.md
git commit -m "$(cat <<'EOF'
docs: ledger row for stand_short_probe_idle_hands_on_back_v1

Record upright-clip retrain vs v2 obese_idle control; margin basin
comparison and training-distribution tripwire read.
EOF
)"
```

- [ ] **Step 4: STOP**

Do not launch training-distribution changes, metadata pipeline, or Phase 2 claim in this plan. If margin tripwire met → write a **separate** training-distribution spec next.

---

## Self-review (plan vs spec)

| Spec requirement | Task |
|---|---|
| Single-variable clip swap only | Tasks 1–2 (verify constants unchanged) |
| Probe clip pre-built + admitted | Task 1 Step 1–2 |
| Obs-faithfulness before launch | Task 1 Step 3 |
| Config-wired post-launch | Task 2 Step 2 |
| Launch command (500 epochs, v2 overrides) | Task 2 Step 1 |
| Training-quality advisory | Task 3 |
| Det eval ≤0.45 m, success 1.0 | Task 4 |
| Policy visual human gate | Task 5 |
| Reference-centered margin + v2 compare | Task 6 |
| Ledger row + Decisions | Task 7 |
| No training-distribution / Phase 2 claim | Task 7 Step 4 STOP |
| Stretch margin criteria documented | Task 6 Step 3 |

No TBD placeholders. `RUN_ID`, paths, and constants used consistently across tasks.
