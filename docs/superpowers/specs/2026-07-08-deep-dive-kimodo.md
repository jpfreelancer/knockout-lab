# Deep-dive (exploratory): Kimodo-SOMA-SEED

**Date:** 2026-07-08
**Scope:** confirm the shipped Kimodo-generated example conversion pipeline works with zero extra setup, and record — without running it — what actually running Kimodo generation would require. Not needed now; scoped for a future combat-clip-generation lever if BONES-SEED's public combat coverage proves too thin (see the BONES-SEED deep-dive doc).
**Sources:** fresh clone at `third_party/ProtoMotions/` (pinned `b93d29c`); `github.com/nv-tlabs/kimodo` README (fetched live, 2026-07-08); this machine's live environment.

---

## 1. Shipped example pipeline — did **not** work with zero extra setup; real gap found and fixed

The plan's assumption (echoing `README.md`/`CLAUDE.md`) was that `pip install -r requirements/genesis.txt` + editable ProtoMotions install "alone already brings in everything needed" for the shipped assets. **This was false, and the gap was hands-on, not documentation-only:**

- `data/soma-kimodo-generated/output.npz` (an example Kimodo-generated SOMA motion, shipped in the checkout) and `data/scripts/convert_soma23_npz_to_proto.py` (the converter that consumes it) both ship in place, exactly as expected — **but running the converter failed immediately**: `ModuleNotFoundError: No module named 'typer'`.
- **Root cause, confirmed against both requirements files side by side:** ProtoMotions' own `requirements_genesis.txt` (27 lines: `typer`, `lightning`, `wandb`, `tensordict`, `hydra-core`, `sentry-sdk`, `open3d`, `dm_control`, `mink`, etc.) declares far more than this project's own `requirements/genesis.txt` (previously 5 lines: `genesis-world`, `torch`, `onnx`, `onnxruntime`, `numpy`). **ProtoMotions' `setup.py` has zero `install_requires`** (`packages=["protomotions"]`, no dependency list at all) — meaning *every* runtime dependency is expected to come from the backend-specific `requirements_<backend>.txt`, not from the editable install. This project's copy silently dropped the majority of them.
- **This is not cosmetic — it would have blocked real training, not just the Kimodo example:** confirmed directly that `protomotions/train_agent.py` does `import wandb` and `from lightning.pytorch.loggers import WandbLogger` at module scope (lines 291-292) — both packages were missing from this project's `requirements/genesis.txt` before this fix. Any attempt to launch training would have failed on import, unrelated to Kimodo.
- **Fixed live** (same class of fix as the institutional-knowledge-audit's finding #12, the `torch` pin): `requirements/genesis.txt` now mirrors ProtoMotions' own `requirements_genesis.txt` line-for-line (plus this project's own `onnx`/`onnxruntime` additions for ONNX export). Installed the missing packages into `.venv_wsl` and **re-ran the exact documented example command**:

```bash
python data/scripts/convert_soma23_npz_to_proto.py \
    --input-dir data/soma-kimodo-generated/ \
    --output-dir /tmp/kimodo_test_proto \
    --input-fps 30 --output-fps 30 --force-remake
```

Result: **succeeded**, producing `/tmp/kimodo_test_proto/output.motion` (`dof_pos: [150, 66]`, `rigid_body_pos: [150, 23, 3]`) — confirming the Kimodo NPZ→`soma23` conversion path works end-to-end once the dependency gap is closed, exactly matching the shape/DOF-count facts established in the soma23 deep-dive doc.
- **New side-effect risk found and checked, not left unexamined:** installing the missing packages pulled in `numpy==1.26.4` (downgraded from `2.2.6`, likely via `dm_control`/`mink`'s own pins), which pip flags as incompatible with the already-installed `opencv-python==5.0.0.93` (`requires numpy>=2`). **Verified empirically this is a soft/non-fatal conflict on this machine**: `import cv2` plus a real `cv2.cvtColor` call both succeeded post-downgrade. Flagged here for visibility, not treated as blocking, since it did not reproduce as an actual runtime failure.

## 2. What actually running Kimodo generation (not just consuming its output) would require

Confirmed directly from `nv-tlabs/kimodo`'s own README (fetched live):

- **Repository:** a separate clone, `github.com/nv-tlabs/kimodo` — not bundled inside ProtoMotions in any form; only its *output format* (NPZ) is consumed by ProtoMotions' converter.
- **Code license:** Apache-2.0 (same permissive tier as ProtoMotions itself).
- **Checkpoints auto-download** — no manual download step; the CLI (`kimodo_gen`) or Python API pulls the selected model from HuggingFace on first use.
- **Checkpoint license — layered, model-choice-dependent, and a real nuance the prior audit finding partially understated:**
  - `Kimodo-SOMA-SEED-v1.1` (trained specifically on the public BONES-SEED, 288 hours) — **NVIDIA Open Model License**, a distinct license from both the code (Apache-2.0) and the BONES-SEED dataset license.
  - The README's own recommendation is explicit: *"we recommend using the models trained on the full Bones Rigplay 1 dataset (700 hours of mocap) for your motion generation needs. The models trained on BONES-SEED... are less capable, but are useful for comparing to other models."* **The higher-quality, recommended default (`Kimodo-SOMA-RP-v1.1`) is trained on Bones Studio's proprietary "Rigplay 1" dataset, not the public BONES-SEED** — a separate, non-public data source whose own commercial-use terms are not addressed by the BONES-SEED license this project already investigated (institutional-knowledge-audit finding #5). If this project ever wants Kimodo's *best* combat-adjacent generation quality rather than the SEED-only variant, that pulls in a second, distinct data-provenance question beyond the one already resolved.
  - `Kimodo-SMPLX-RP-v1` uses the stricter **NVIDIA R&D/Internal Scientific Research license** (non-commercial-oriented) — irrelevant to this project's SOMA-skeleton path, but confirms license terms vary meaningfully by model variant, not just by dataset.
- **Hardware — a real, sized risk on this exact machine, not a formality:** the README states Kimodo needs **~17GB VRAM for full-GPU generation** (dominated by the text-embedding model), with a documented fallback (`TEXT_ENCODER_DEVICE=cpu` env var) reducing this to **<3GB VRAM** at some speed cost. **This machine's GPU (confirmed via `nvidia-smi`) is an RTX 4060 Ti with 16380 MiB (16 GB) VRAM** — below the ~17GB full-GPU figure. Running Kimodo generation locally on this machine would very likely require the `TEXT_ENCODER_DEVICE=cpu` fallback (or a larger GPU), not the default all-GPU path — a concrete, machine-specific finding worth recording before ever attempting real generation here, rather than discovering it mid-run.
- **Output format compatibility — already confirmed working (§1):** Kimodo's default NPZ output (`posed_joints`, `global_rot_mats`, `local_rot_mats`, `foot_contacts`, plus root-trajectory fields) for the SOMA model variant is exactly the format `convert_soma23_npz_to_proto.py` expects and was just verified to consume successfully.
- **No new install needed inside `knockout-lab-v2` itself** to try the *shipped example* — only actually *generating new* Kimodo motions would require cloning `nv-tlabs/kimodo` separately, its own environment setup, and the VRAM/license considerations above.

## Summary

| Question | Answer | Evidence |
|---|---|---|
| Shipped example works with zero extra setup? | **No** — `requirements/genesis.txt` was missing most of ProtoMotions' own declared runtime deps (`typer`, `lightning`, `wandb`, etc.); fixed live, then verified working | direct run, `ModuleNotFoundError` → fixed → successful conversion |
| Was this Kimodo-specific or broader? | **Broader** — `train_agent.py` itself imports `wandb`/`lightning` at module scope; the gap would have blocked real training too | `grep` of `train_agent.py` imports |
| Real repo needed for generation | `nv-tlabs/kimodo`, Apache-2.0 code | live README fetch |
| Checkpoint auto-download | Yes, via HuggingFace on first CLI/API use | live README fetch |
| Checkpoint license (BONES-SEED-trained variant) | NVIDIA Open Model License — separate from code license and BONES-SEED dataset license | live README fetch |
| Recommended (higher-quality) model's training data | Bones Studio's **proprietary Rigplay 1** (700h), not public BONES-SEED — a second, unresolved data-provenance question if ever used | live README fetch |
| VRAM requirement | ~17GB full-GPU (text encoder is the driver); <3GB with `TEXT_ENCODER_DEVICE=cpu` fallback | live README fetch |
| This machine's VRAM | 16GB (RTX 4060 Ti) — below the ~17GB full-GPU figure | `nvidia-smi` |
| Output format compatibility | Confirmed working end-to-end with `convert_soma23_npz_to_proto.py` | live run, `/tmp/kimodo_test_proto/output.motion` produced |
