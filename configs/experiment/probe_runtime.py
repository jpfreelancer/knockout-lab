"""Shared short-probe training runtime — epoch math and CLI overrides.

Single source of truth for probe length and in-run eval cadence; experiment
modules re-export these symbols for the launcher."""
from __future__ import annotations

SHORT_PROBE_EPOCHS = 500
_EVAL_METRICS_EVERY_CAP = 50
EVAL_METRICS_EVERY = min(_EVAL_METRICS_EVERY_CAP, SHORT_PROBE_EPOCHS)


def training_max_steps_for_epochs(epochs: int, num_envs: int, num_steps: int, world_size: int) -> int:
    """Inverse of agent.py's max_epochs = training_max_steps // total_envs //
    num_steps. Returns the smallest training_max_steps giving exactly `epochs`."""
    total_envs = num_envs * world_size
    return epochs * total_envs * num_steps


def build_train_overrides(
    num_envs: int,
    num_steps: int,
    world_size: int = 1,
    epochs: int | None = None,
) -> list[str]:
    """CLI overrides wired by launch_short_probe — derived from SHORT_PROBE_EPOCHS unless overridden."""
    resolved_epochs = SHORT_PROBE_EPOCHS if epochs is None else epochs
    training_max_steps = training_max_steps_for_epochs(
        resolved_epochs, num_envs, num_steps, world_size,
    )
    eval_every = min(_EVAL_METRICS_EVERY_CAP, resolved_epochs)
    return [
        f"agent.training_max_steps={training_max_steps}",
        f"agent.num_steps={num_steps}",
        f"agent.evaluator.eval_metrics_every={eval_every}",
    ]
