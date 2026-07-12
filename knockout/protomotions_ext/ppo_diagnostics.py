"""PPO diagnostic key contract for post-training training-quality reads."""
from __future__ import annotations

_PRESENT_IN_VENDORED = (
    "critic/explained_variance",
    "actor/kl",
    "actor/approx_kl",
    "actor/std_mean",
    "eval/gt_error/mean",
    "eval/gr_error/mean",
    "eval/max_joint_error/mean",
    "eval/success_rate",
    "info/episode_length",
)

_NOT_LOGGED = (
    "kl_max_per_dim",
)


def required_diagnostic_keys() -> tuple[str, ...]:
    return _PRESENT_IN_VENDORED


def enrich_metrics(metrics: dict, **_ignored) -> dict:
    """Identity passthrough. Per-dim KL / custom action_std enrichment removed
    until a tracked extension logs them (no vendor edits)."""
    return dict(metrics)
