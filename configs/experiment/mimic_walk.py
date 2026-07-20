"""BeyondMimic locomotion experiment: composition home for training runtime.

Reward recipe is vendored examples/experiments/mimic/mlp_bm_l2c2.py VERBATIM
(heading-invariant, region-weighted sigma tracking; RSI + DR + push ship
INSIDE the recipe — see spec 2026-07-16-locomotion-walk-run-training-design.md
§3). Thresholds live in a gate profile this module only SELECTS. Probe epoch
math lives in probe_runtime. Genesis integration lives in genesis_runtime.
Sim params (fps/decimation/substeps) live in soma23 robot_config — not here."""
from __future__ import annotations

import argparse

from protomotions.components.terrains.config import TerrainConfig

from examples.experiments.mimic.mlp_bm_l2c2 import (
    agent_config,
    apply_inference_overrides,
    configure_robot_and_simulator,
    env_config,
    motion_lib_config,
    scene_lib_config,
    terrain_config as _bm_terrain_config,
)

from configs.experiment.probe_runtime import (  # noqa: F401 — launcher public surface
    EVAL_METRICS_EVERY,
    SHORT_PROBE_EPOCHS,
    build_train_overrides,
    training_max_steps_for_epochs,
)
from knockout.protomotions_ext.genesis_runtime import (
    ensure_genesis_integration,
    terrain_with_ndarray_proportions,
)

ensure_genesis_integration()

GATE_PROFILE = "locomotion_readiness_v1"


def terrain_config(args: argparse.Namespace) -> TerrainConfig:
    return terrain_with_ndarray_proportions(_bm_terrain_config(args))
