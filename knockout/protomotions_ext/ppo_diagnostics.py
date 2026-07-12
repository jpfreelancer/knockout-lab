"""PPO diagnostic key contract for short-probe rung 4."""
from __future__ import annotations

import torch

_PRESENT_IN_VENDORED = (
    "critic/explained_variance",
    "actor/kl",
    "eval/gt_error/mean",
    "eval/gr_error/mean",
    "eval/max_joint_error/mean",
)

_DERIVED_HERE = (
    "action_std",
    "kl_max_per_dim",
)


def required_diagnostic_keys() -> tuple[str, ...]:
    return _PRESENT_IN_VENDORED + _DERIVED_HERE


def enrich_metrics(
    metrics: dict,
    action_std: float | None = None,
    kl_per_dim: torch.Tensor | None = None,
) -> dict:
    """Add derived diagnostics not logged by vendored PPO."""
    out = dict(metrics)
    if action_std is not None:
        out["action_std"] = action_std
    if kl_per_dim is not None:
        out["kl_max_per_dim"] = float(kl_per_dim.max())
    return out
