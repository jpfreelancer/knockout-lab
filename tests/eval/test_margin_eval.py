import json
import math
from pathlib import Path

import pytest
import torch
from protomotions.utils.rotations import quat_from_angle_axis, quat_mul

from knockout.eval.margin_eval import (
    KICK_FRAME,
    build_schedule,
    compose_reference_root_kick,
    default_margin_out_dir,
    kick_quat_xyzw,
    pick_worst_condition,
    projected_gravity_horizontal,
    write_margin_report,
)


def test_build_schedule_names_axis_sign_amp():
    sched = build_schedule(amplitudes_deg=(5.0,), axes=("pitch", "roll"))
    names = [c.name for c in sched]
    assert names == ["pitch_+5", "pitch_-5", "roll_+5", "roll_-5"]
    assert all(c.amplitude_deg == 5.0 or c.amplitude_deg == -5.0 for c in sched)


def test_kick_quat_pitch_increases_pg_horizontal():
    device = torch.device("cpu")
    identity = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    kicked = kick_quat_xyzw("pitch", 30.0, device=device)
    composed = quat_mul(kicked, identity, w_last=True)
    pg = projected_gravity_horizontal(composed)
    assert pg > 0.4


def _geodesic_deg(q1: torch.Tensor, q2: torch.Tensor) -> float:
    dot = (q1 * q2).sum(-1).abs().clamp(max=1.0)
    return float(torch.rad2deg(2.0 * torch.acos(dot)).mean().item())


def test_compose_reference_roll_geodesic_symmetric_from_leaned_spawn():
    yaw = math.radians(40.0)
    roll0 = math.radians(25.0)
    q_yaw = quat_from_angle_axis(
        torch.tensor([yaw]), torch.tensor([[0.0, 0.0, 1.0]]), w_last=True
    )
    q_roll = quat_from_angle_axis(
        torch.tensor([roll0]), torch.tensor([[1.0, 0.0, 0.0]]), w_last=True
    )
    leaned = quat_mul(q_yaw, q_roll, w_last=True)

    plus = compose_reference_root_kick(leaned, "roll", 10.0)
    minus = compose_reference_root_kick(leaned, "roll", -10.0)
    assert _geodesic_deg(plus, leaned) == pytest.approx(10.0, abs=1e-3)
    assert _geodesic_deg(minus, leaned) == pytest.approx(10.0, abs=1e-3)
    assert projected_gravity_horizontal(plus) != pytest.approx(
        projected_gravity_horizontal(minus), abs=1e-3
    )


def test_compose_reference_pitch_geodesic_symmetric_from_leaned_spawn():
    yaw = math.radians(-15.0)
    pitch0 = math.radians(18.0)
    q_yaw = quat_from_angle_axis(
        torch.tensor([yaw]), torch.tensor([[0.0, 0.0, 1.0]]), w_last=True
    )
    q_pitch = quat_from_angle_axis(
        torch.tensor([pitch0]), torch.tensor([[0.0, 1.0, 0.0]]), w_last=True
    )
    leaned = quat_mul(q_yaw, q_pitch, w_last=True)
    plus = compose_reference_root_kick(leaned, "pitch", 5.0)
    minus = compose_reference_root_kick(leaned, "pitch", -5.0)
    assert _geodesic_deg(plus, leaned) == pytest.approx(5.0, abs=1e-3)
    assert _geodesic_deg(minus, leaned) == pytest.approx(5.0, abs=1e-3)


def test_compose_reference_amp0_returns_reference_unchanged():
    leaned = quat_from_angle_axis(
        torch.tensor([math.radians(20.0)]),
        torch.tensor([[1.0, 0.0, 0.0]]),
        w_last=True,
    )
    same = compose_reference_root_kick(leaned, "roll", 0.0)
    assert torch.allclose(same, leaned, atol=1e-7)


def test_write_margin_report_round_trip(tmp_path: Path):
    out = tmp_path / "margin_report.json"
    payload = write_margin_report(
        out,
        checkpoint="/c/last.ckpt",
        simulator="genesis",
        gate_profile="stand_readiness_v1",
        compare_to_gt_error_m=0.45,
        clean={"eval/gt_error/mean": 0.057, "eval/success_rate": 1.0},
        conditions=[
            {
                "name": "pitch_+5",
                "axis": "pitch",
                "amplitude_deg": 5.0,
                "metrics": {"eval/gt_error/mean": 0.08, "eval/success_rate": 1.0},
                "delta_gt_error_vs_clean": 0.023,
                "pg_horizontal_after_kick": 0.09,
            }
        ],
        worst_condition="pitch_+5",
        human_notes=None,
        kick_frame=KICK_FRAME,
    )
    loaded = json.loads(out.read_text())
    assert "passed" not in loaded
    assert loaded["kick_frame"] == "reference_body"
    assert loaded["worst_condition"] == "pitch_+5"
    assert loaded["conditions"][0]["delta_gt_error_vs_clean"] == pytest.approx(0.023)
    assert payload == loaded


def test_write_margin_report_includes_kick_frame(tmp_path: Path):
    out = tmp_path / "margin_report.json"
    write_margin_report(
        out,
        checkpoint="/c/last.ckpt",
        simulator="genesis",
        gate_profile="stand_readiness_v1",
        compare_to_gt_error_m=0.45,
        clean={"eval/gt_error/mean": 0.05, "eval/success_rate": 1.0},
        conditions=[],
        worst_condition=None,
        human_notes=None,
        kick_frame=KICK_FRAME,
    )
    loaded = json.loads(out.read_text())
    assert loaded["kick_frame"] == "reference_body"


def test_default_margin_out_dir(tmp_path: Path):
    ckpt = tmp_path / "stand_short_probe_idle_loop_v2" / "last.ckpt"
    ckpt.parent.mkdir()
    ckpt.write_text("x")
    out = default_margin_out_dir(ckpt, eval_root=tmp_path / "eval")
    assert out == tmp_path / "eval" / "stand_short_probe_idle_loop_v2" / "margin"


def test_pick_worst_condition_by_gt_error():
    conditions = [
        {"name": "a", "metrics": {"eval/gt_error/mean": 0.1}},
        {"name": "b", "metrics": {"eval/gt_error/mean": 0.4}},
        {"name": "c", "metrics": {"eval/gt_error/mean": 0.2}},
    ]
    assert pick_worst_condition(conditions) == "b"
