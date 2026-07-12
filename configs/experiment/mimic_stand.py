"""Plain-Mimic stand experiment: the composition home for training runtime
config. Reward recipe is the vendored examples/experiments/mimic/mlp.py
VERBATIM (no coef/shape changes). Thresholds live in a gate profile this module
only SELECTS. Genesis sim params: fps=60, decimation=2, substeps=2 (soma23
robot_config default -- not restated here)."""
from __future__ import annotations

import argparse

import numpy as np
from protomotions.components.terrains.config import TerrainConfig

from examples.experiments.mimic.mlp import (
    agent_config,
    apply_inference_overrides,
    configure_robot_and_simulator,
    env_config,
    motion_lib_config,
    scene_lib_config,
)

from knockout.eval.gate_profiles import get_profile
from knockout.protomotions_ext.genesis_runtime import apply_genesis_integration_shims

apply_genesis_integration_shims()


def terrain_config(args: argparse.Namespace) -> TerrainConfig:
    """Flat terrain with array-like proportions (Genesis .sum() upstream bug)."""
    return TerrainConfig(terrain_proportions=np.array(TerrainConfig().terrain_proportions))

GATE_PROFILE = "stand_readiness_v1"
SHORT_PROBE_EPOCHS = get_profile(GATE_PROFILE).short_probe_epochs


def training_max_steps_for_epochs(epochs: int, num_envs: int, num_steps: int, world_size: int) -> int:
    """Inverse of agent.py's max_epochs = training_max_steps // total_envs //
    num_steps. Returns the smallest training_max_steps giving exactly `epochs`."""
    total_envs = num_envs * world_size
    return epochs * total_envs * num_steps
