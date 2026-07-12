"""Batch correct+admit orchestration: correct once, record physical admission and
stand membership per clip, emit stand-set manifest."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from protomotions.components.motion_lib import MotionLib, MotionLibConfig

from configs.robot.soma23 import soma23_robot_config
from knockout.eval.harness import GenesisEvalSession
from knockout.eval.suites.clip_admission import SourceTopology, run_clip_admission
from knockout.motion.left_x_correction import correct_left_x_on_disk
from knockout.motion.provenance import (
    CorrectionProvenance,
    read_provenance,
    sha256_of_file,
    write_provenance,
)
from knockout.motion.stand_membership import stand_membership


def _physical_admission(motion_file: str, motion_id: int, run_root: Path, device: str, gate_version: str) -> bool:
    result, _ = run_clip_admission(
        motion_file=motion_file,
        source_topology=SourceTopology.SOMA_SUBSELECT,
        device=device,
        run_root=run_root,
        motion_id=motion_id,
        gate_version=gate_version,
    )
    return result.passed


def _stand_membership_for_clip(motion_file: str, motion_id: int, device: str, gate_version: str) -> bool:
    session = GenesisEvalSession(
        motion_file=motion_file, device=device, motion_id=motion_id, gate_version=gate_version,
        require_admission_passed=False,
    )
    session.setup()
    try:
        replay = session.replay_motion(motion_id=motion_id)
        dt = float(session.motion_lib.motion_dt[motion_id].item())
        contacts = replay.reference_contacts
        if contacts is None:
            contacts = torch.zeros(replay.rigid_body_pos.shape[0], len(session.kinematic_info.body_names))
        return stand_membership(
            replay.rigid_body_pos,
            replay.reference_dof_pos,
            contacts,
            list(session.kinematic_info.body_names),
            dt,
        ).is_member
    finally:
        session.close()


def build_stand_set(
    src_pt: str, out_dir: Path, gate_version: str, device: str = "cpu",
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ki = soma23_robot_config().kinematic_info
    dof_names, body_names = list(ki.dof_names), list(ki.body_names)
    corrected = str(out_dir / "corrected.pt")
    correct_left_x_on_disk(src_pt, corrected, dof_names, body_names)
    write_provenance(corrected, CorrectionProvenance(
        source_digest=sha256_of_file(src_pt),
        corrected_digest=sha256_of_file(corrected),
        correction_algo="left_x_sign_v1",
        gate_version=gate_version,
        admission_passed=False,
    ))

    lib = MotionLib(config=MotionLibConfig(motion_file=corrected), device="cpu")
    manifest: dict[str, dict] = {}
    all_phys = True
    for motion_id in range(lib.num_motions()):
        phys = _physical_admission(corrected, motion_id, out_dir, device, gate_version)
        is_stand = _stand_membership_for_clip(corrected, motion_id, device, gate_version)
        manifest[str(motion_id)] = {
            "physical_admission": phys,
            "stand_membership": is_stand,
            "in_stand_set": phys and is_stand,
        }
        if not phys:
            all_phys = False

    prov = read_provenance(corrected)
    assert prov is not None
    write_provenance(corrected, CorrectionProvenance(
        source_digest=prov.source_digest,
        corrected_digest=prov.corrected_digest,
        correction_algo=prov.correction_algo,
        gate_version=prov.gate_version,
        admission_passed=all_phys,
    ))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest
