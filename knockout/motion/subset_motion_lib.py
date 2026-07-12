"""Extract one or more motions from a packaged MotionLib .pt without re-converting."""
from __future__ import annotations

from collections.abc import Sequence

import torch

_PER_FRAME_FIELDS = (
    "gts",
    "grs",
    "gvs",
    "gavs",
    "dvs",
    "dps",
    "contacts",
)
_OPTIONAL_PER_FRAME_FIELDS = ("lrs", "goal_states")
_PER_MOTION_FIELDS = (
    "motion_dt",
    "motion_lengths",
    "motion_num_frames",
    "motion_weights",
)


def subset_motion_lib_packed(packed: dict, motion_ids: Sequence[int]) -> dict:
    if not motion_ids:
        raise ValueError("motion_ids must be non-empty")

    num_motions = len(packed["motion_files"])
    for motion_id in motion_ids:
        if motion_id < 0 or motion_id >= num_motions:
            raise IndexError(
                f"motion_id {motion_id} out of range for {num_motions} motions"
            )

    length_starts = packed["length_starts"]
    motion_num_frames = packed["motion_num_frames"]
    spans = [
        (
            int(length_starts[motion_id].item()),
            int(length_starts[motion_id].item()) + int(motion_num_frames[motion_id].item()),
        )
        for motion_id in motion_ids
    ]

    out: dict = {}
    for field_name in _PER_FRAME_FIELDS:
        out[field_name] = torch.cat(
            [packed[field_name][start:end] for start, end in spans], dim=0
        )

    for field_name in _OPTIONAL_PER_FRAME_FIELDS:
        if field_name in packed and packed[field_name] is not None:
            out[field_name] = torch.cat(
                [packed[field_name][start:end] for start, end in spans], dim=0
            )

    index = torch.tensor(motion_ids, dtype=torch.long)
    for field_name in _PER_MOTION_FIELDS:
        out[field_name] = packed[field_name][index].clone()

    motion_files = packed["motion_files"]
    out["motion_files"] = tuple(motion_files[int(motion_id)] for motion_id in motion_ids)

    frame_counts = out["motion_num_frames"].tolist()
    length_starts_out = [0]
    for frame_count in frame_counts[:-1]:
        length_starts_out.append(length_starts_out[-1] + int(frame_count))
    out["length_starts"] = torch.tensor(length_starts_out, dtype=torch.long)

    return out


def subset_motion_lib_file(
    src_pt: str, motion_ids: Sequence[int], dst_pt: str,
) -> dict:
    packed = torch.load(src_pt, map_location="cpu", weights_only=False)
    subset = subset_motion_lib_packed(packed, motion_ids)
    torch.save(subset, dst_pt)
    return subset
