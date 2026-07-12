"""Bake the soma23 left-_x sign correction onto a packaged MotionLib .pt.

Equivalent to the validated runtime patch (knockout/eval/soma23_motion.py):
negating the vector-x component of a body's local quaternion negates only the
_x exp-map channel that get_motion_state decodes, leaving _y/_z and the global
body trajectory (gts/grs) unchanged. See the plan's ground-truth section and
docs/superpowers/specs/2026-07-10-soma23-left-side-dof-sign-bug-findings.md."""
from __future__ import annotations

import torch

from knockout.eval.soma23_motion import SOMA23_LEFT_X_DOF_NAMES


def left_x_dof_indices(dof_names: list[str]) -> list[int]:
    return [dof_names.index(name) for name in SOMA23_LEFT_X_DOF_NAMES]


def left_x_body_indices(body_names: list[str]) -> list[int]:
    return [body_names.index(name[: -len("_x")]) for name in SOMA23_LEFT_X_DOF_NAMES]


def correct_left_x_on_disk(
    src_pt: str, dst_pt: str, dof_names: list[str], body_names: list[str]
) -> None:
    """Read src_pt, negate left-_x on lrs (driving field) + dps/dvs (exact
    frame), write dst_pt. Body/DOF indices are resolved by NAME (clean-code /
    genesis rule: never by hardcoded position/offset). Pure involutive
    transform; re-correction protection lives in the shared factory, not here."""
    data = torch.load(src_pt, weights_only=False)
    assert data.get("lrs") is not None, f"{src_pt} has no lrs; correction has no effect on get_motion_state"

    body_idx = left_x_body_indices(body_names)
    lrs = data["lrs"].clone()
    lrs[:, body_idx, 0] *= -1  # xyzw: negate vector-x -> negates exp_map _x only
    data["lrs"] = lrs

    dof_idx = torch.tensor(left_x_dof_indices(dof_names), dtype=torch.long)
    for key in ("dps", "dvs"):
        if data.get(key) is not None:
            t = data[key].clone()
            t[:, dof_idx] *= -1
            data[key] = t

    torch.save(data, dst_pt)
