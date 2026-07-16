"""Confirm the reference root lean directly from MotionLib (no Genesis env).

Reads root rotation from the clip .pt via MotionLib.get_motion_state_exact_frame
and computes projected-gravity lean per frame -- independent of the env reset
path that produced the 16.8 deg spawn measurement.
"""
from __future__ import annotations

import argparse
import math

import torch
from protomotions.components.motion_lib import MotionLib, MotionLibConfig
from protomotions.utils.rotations import quat_rotate_inverse

STAND_MOTION_FILE = "runs/stand_probe/idle_loop_v1/stand_motion.pt"


def _lean(root_rot: torch.Tensor, *, w_last: bool) -> dict:
    g = torch.tensor([[0.0, 0.0, -1.0]], dtype=root_rot.dtype)
    pg = quat_rotate_inverse(root_rot.view(1, 4), g, w_last=w_last)[0]
    horiz = float(pg[:2].norm())
    return {
        "pg": [round(float(x), 4) for x in pg],
        "pg_horizontal": round(horiz, 4),
        "lean_deg": round(math.degrees(math.asin(min(1.0, horiz))), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion-file", default=STAND_MOTION_FILE)
    ap.add_argument("--motion-id", type=int, default=0)
    ap.add_argument("--frames", default="0,1,10,30")
    args = ap.parse_args()

    lib = MotionLib(config=MotionLibConfig(motion_file=args.motion_file), device="cpu")
    n_motions = lib.num_motions()
    n_frames = int(lib.get_motion_num_frames(torch.tensor([args.motion_id])).item())
    print(f"motion_file={args.motion_file} num_motions={n_motions} "
          f"motion_id={args.motion_id} num_frames={n_frames}")

    for f in [int(x) for x in args.frames.split(",")]:
        if f >= n_frames:
            continue
        st = lib.get_motion_state_exact_frame(
            torch.tensor([args.motion_id]), torch.tensor([f])
        )
        root_rot = st.root_rot[0].cpu()
        xyzw = _lean(root_rot, w_last=True)
        wxyz = _lean(root_rot, w_last=False)
        print(f"frame {f:>3}: root_rot={[round(float(x),4) for x in root_rot]}")
        print(f"           xyzw-> {xyzw}")
        print(f"           wxyz-> {wxyz}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
