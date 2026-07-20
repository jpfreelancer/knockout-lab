"""Plain-Mimic stand experiment: the composition home for training runtime
config. Reward recipe is the vendored examples/experiments/mimic/mlp.py
VERBATIM (no coef/shape changes). Thresholds live in a gate profile this module
only SELECTS. Genesis sim params: fps=60, decimation=2, substeps=2 (soma23
robot_config default -- not restated here)."""
from __future__ import annotations

import argparse

from protomotions.components.terrains.config import TerrainConfig

from examples.experiments.mimic.mlp import (
    agent_config,
    apply_inference_overrides,
    configure_robot_and_simulator,
    env_config,
    motion_lib_config,
    scene_lib_config,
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

GATE_PROFILE = "stand_readiness_v1"


def terrain_config(args: argparse.Namespace) -> TerrainConfig:
    return terrain_with_ndarray_proportions(
        TerrainConfig(terrain_proportions=TerrainConfig().terrain_proportions)
    )
