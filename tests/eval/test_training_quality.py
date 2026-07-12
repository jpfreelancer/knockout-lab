import json
from pathlib import Path

import pytest
from torch.utils.tensorboard import SummaryWriter

from knockout.eval.gate_profiles import STAND_READINESS_V1
from knockout.eval.result import SuiteResult
from knockout.eval.training_quality import (
    evaluate_training_quality,
    find_event_dir,
    load_scalar_series,
)


def test_load_scalar_series_reads_tags(tmp_path):
    logdir = tmp_path / "lightning_logs" / "version_0"
    logdir.mkdir(parents=True)
    w = SummaryWriter(str(logdir))
    w.add_scalar("critic/explained_variance", 0.5, 0)
    w.add_scalar("critic/explained_variance", 0.95, 10)
    w.add_scalar("actor/std_mean", 0.2, 0)
    w.add_scalar("actor/std_mean", 0.25, 10)
    w.close()

    event_dir = find_event_dir(tmp_path)
    series = load_scalar_series(event_dir, ["critic/explained_variance", "actor/std_mean"])
    assert series["critic/explained_variance"][-1][1] == pytest.approx(0.95, abs=1e-5)
    assert len(series["actor/std_mean"]) == 2


def test_evaluate_training_quality_passes_healthy_run(tmp_path):
    logdir = tmp_path / "lightning_logs" / "version_0"
    logdir.mkdir(parents=True)
    w = SummaryWriter(str(logdir))
    for step, ev, std in [(0, 0.4, 0.2), (50, 0.9, 0.22), (100, 0.95, 0.23)]:
        w.add_scalar("critic/explained_variance", ev, step)
        w.add_scalar("actor/std_mean", std, step)
    w.close()

    det = {
        "evaluation_log": {"eval/gt_error/mean": 0.2, "eval/success_rate": 0.8},
        "num_eval_items": 1,
    }
    det_path = tmp_path / "deterministic_eval.json"
    det_path.write_text(json.dumps(det))

    suite = evaluate_training_quality(
        tmp_path,
        profile=STAND_READINESS_V1,
        deterministic_eval_path=det_path,
        mode="establish_baseline",
    )
    assert isinstance(suite, SuiteResult)
    assert suite.suite_name == "training_quality"
    by_name = {c.name: c for c in suite.checks}
    assert by_name["explained_variance"].passed is True
    assert by_name["tracking_gt_error"].passed is True
    assert by_name["action_std_drift"].passed is True
    assert "kl_max_per_dim" not in by_name


def test_evaluate_training_quality_fails_high_gt_error(tmp_path):
    logdir = tmp_path / "lightning_logs" / "version_0"
    logdir.mkdir(parents=True)
    w = SummaryWriter(str(logdir))
    w.add_scalar("critic/explained_variance", 0.95, 1)
    w.add_scalar("actor/std_mean", 0.2, 1)
    w.close()
    det_path = tmp_path / "deterministic_eval.json"
    det_path.write_text(json.dumps({
        "evaluation_log": {"eval/gt_error/mean": 0.9, "eval/success_rate": 0.0},
        "num_eval_items": 1,
    }))
    suite = evaluate_training_quality(
        tmp_path,
        profile=STAND_READINESS_V1,
        deterministic_eval_path=det_path,
        mode="establish_baseline",
    )
    assert suite.passed is False
    assert any(c.name == "tracking_gt_error" and not c.passed for c in suite.checks)
