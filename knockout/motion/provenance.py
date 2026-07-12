"""Content-bound correction provenance as a JSON sidecar next to the .pt.
Embedded MotionLib keys do not survive save/load (RobotState.from_dict drops
non-dataclass keys; save_to_file writes only _fields) -- so provenance MUST be
a sidecar."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

_SIDECAR_SUFFIX = ".provenance.json"


@dataclass(frozen=True)
class CorrectionProvenance:
    source_digest: str
    corrected_digest: str
    correction_algo: str
    gate_version: str
    admission_passed: bool


def sha256_of_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance_path_for(pt_path: str) -> Path:
    return Path(str(pt_path) + _SIDECAR_SUFFIX)


def write_provenance(pt_path: str, provenance: CorrectionProvenance) -> Path:
    out = provenance_path_for(pt_path)
    out.write_text(json.dumps(asdict(provenance), indent=2, sort_keys=True))
    return out


def read_provenance(pt_path: str) -> CorrectionProvenance | None:
    path = provenance_path_for(pt_path)
    if not path.exists():
        return None
    return CorrectionProvenance(**json.loads(path.read_text()))
