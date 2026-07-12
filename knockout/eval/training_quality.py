"""Post-training training-quality gate: TensorBoard parse + GateProfile compare."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from knockout.eval.gate_profiles import GateProfile
from knockout.eval.result import CheckResult, SuiteResult

REQUIRED_TB_TAGS = [
    "critic/explained_variance",
    "actor/std_mean",
]


def find_event_dir(run_dir: Path) -> Path:
    """Prefer lightning_logs/version_*; fall back to any events file under run_dir."""
    lightning = run_dir / "lightning_logs"
    if lightning.is_dir():
        versions = sorted(lightning.glob("version_*"))
        for v in reversed(versions):
            if any(v.glob("events.out.tfevents.*")):
                return v
    matches = list(run_dir.rglob("events.out.tfevents.*"))
    if not matches:
        raise FileNotFoundError(f"no TensorBoard event files under {run_dir}")
    return matches[0].parent


def load_scalar_series(
    event_dir: Path, tags: list[str],
) -> dict[str, list[tuple[int, float]]]:
    ea = EventAccumulator(str(event_dir))
    ea.Reload()
    available = set(ea.Tags().get("scalars", []))
    out: dict[str, list[tuple[int, float]]] = {}
    for tag in tags:
        if tag not in available:
            out[tag] = []
            continue
        out[tag] = [(s.step, float(s.value)) for s in ea.Scalars(tag)]
    return out


def evaluate_training_quality(
    run_dir: Path,
    *,
    profile: GateProfile,
    deterministic_eval_path: Path | None = None,
    mode: Literal["establish_baseline", "vs_baseline"] = "establish_baseline",
) -> SuiteResult:
    if mode != "establish_baseline":
        raise NotImplementedError("vs_baseline mode not implemented in v1")

    event_dir = find_event_dir(run_dir)
    series = load_scalar_series(event_dir, REQUIRED_TB_TAGS)
    suite = SuiteResult(suite_name="training_quality")

    ev = series["critic/explained_variance"]
    if not ev:
        raise FileNotFoundError("missing required TB tag critic/explained_variance")
    ev_final = ev[-1][1]
    suite.add(CheckResult(
        name="explained_variance",
        passed=ev_final >= profile.explained_variance_min,
        backend="tensorboard",
        evidence={"final": ev_final, "steps": len(ev)},
        threshold={"explained_variance_min": profile.explained_variance_min},
    ))

    std = series["actor/std_mean"]
    if not std:
        suite.add(CheckResult(
            name="action_std_drift",
            passed=True,
            backend="tensorboard",
            evidence={"skipped": True, "reason": "actor/std_mean not logged in this run"},
            threshold={"action_std_drift_max": profile.action_std_drift_max},
        ))
    else:
        values = [v for _, v in std]
        drift = max(values) - min(values)
        suite.add(CheckResult(
            name="action_std_drift",
            passed=drift <= profile.action_std_drift_max,
            backend="tensorboard",
            evidence={"drift": drift, "min": min(values), "max": max(values)},
            threshold={"action_std_drift_max": profile.action_std_drift_max},
        ))

    gt_error = None
    success_rate = None
    tb_eval = load_scalar_series(event_dir, ["eval/gt_error/mean", "eval/success_rate"])
    if tb_eval["eval/gt_error/mean"]:
        gt_error = tb_eval["eval/gt_error/mean"][-1][1]
    if tb_eval["eval/success_rate"]:
        success_rate = tb_eval["eval/success_rate"][-1][1]

    if gt_error is None:
        if deterministic_eval_path is None or not deterministic_eval_path.is_file():
            raise FileNotFoundError(
                "eval/gt_error/mean missing from TB and no deterministic_eval.json supplied"
            )
        det = json.loads(deterministic_eval_path.read_text())
        gt_error = float(det["evaluation_log"]["eval/gt_error/mean"])
        success_rate = float(det["evaluation_log"].get("eval/success_rate", float("nan")))

    suite.add(CheckResult(
        name="tracking_gt_error",
        passed=gt_error <= profile.tracking_offbaseline_gt_error_max,
        backend="tensorboard_or_deterministic_eval",
        evidence={"eval/gt_error/mean": gt_error, "eval/success_rate": success_rate},
        threshold={"tracking_gt_error_max_absolute": profile.tracking_offbaseline_gt_error_max},
    ))
    return suite


def write_training_quality_result(
    suite: SuiteResult, out: Path, extra: dict[str, Any] | None = None,
) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = suite.to_dict()
    if extra:
        payload.update(extra)
    out.write_text(json.dumps(payload, indent=2, default=str))
    return out
