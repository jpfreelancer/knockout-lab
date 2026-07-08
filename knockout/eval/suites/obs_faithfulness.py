"""Obs-faithfulness suite: quaternion, DOF order, contact wiring -- the
highest-leverage bug-class prevention (66 DOF, 3-hinge joints; wxyz/xyzw split)."""
from __future__ import annotations

from pathlib import Path

from knockout.eval.checks.obs_faithfulness import (
    contact_buffer_is_common_ordered,
    dof_channel_order_matches_kinematic_info,
    post_reset_contact_nonzero,
    projected_gravity_reflects_forced_tilt,
    quaternion_converted_once,
)
from knockout.eval.harness import GenesisEvalSession
from knockout.eval.result import RUNS_EVAL_ROOT, SuiteResult, write_run


def run_obs_faithfulness(device: str = "cuda", run_root: Path | None = None) -> SuiteResult:
    result = SuiteResult(suite_name="obs_faithfulness")
    session = GenesisEvalSession(motion_file=None, device=device)
    session.setup()

    try:
        result.add(dof_channel_order_matches_kinematic_info(session))
        result.add(projected_gravity_reflects_forced_tilt(session))
        result.add(post_reset_contact_nonzero(session))
        result.add(quaternion_converted_once(session))
        result.add(contact_buffer_is_common_ordered(session))
    finally:
        session.close()

    write_run(result, root=run_root or RUNS_EVAL_ROOT)
    return result
