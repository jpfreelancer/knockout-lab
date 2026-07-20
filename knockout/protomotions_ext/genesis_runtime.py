"""Genesis integration shims required for training on the vendored stack.

Pristine train_agent.py has no knockout extension point; experiment modules call
ensure_genesis_integration() at import so the train subprocess is patched before
BaseEnv construction. Eval applies the same from knockout.eval.harness."""
from __future__ import annotations

import numpy as np
from protomotions.components.terrains.config import TerrainConfig

from knockout.eval.harness import _patch_genesis_contact_buf_return_type


def ensure_genesis_integration() -> None:
    """Idempotent Genesis contact-buf RobotState wrap (see harness for WHY)."""
    _patch_genesis_contact_buf_return_type()


def apply_genesis_integration_shims() -> None:
    """Backward-compatible alias for ensure_genesis_integration."""
    ensure_genesis_integration()


def terrain_with_ndarray_proportions(terrain_cfg: TerrainConfig) -> TerrainConfig:
    """GenesisSimulator._add_terrain calls .sum() on terrain_proportions;
    list proportions raise. Coerce once here — never in each experiment."""
    terrain_cfg.terrain_proportions = np.asarray(terrain_cfg.terrain_proportions)
    return terrain_cfg
