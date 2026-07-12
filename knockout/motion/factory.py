"""Shared MotionLib factory/preflight used by BOTH training and eval. Enforces
exactly one correction owner and refuses to build an env on unverified data.
An eval-only admission CLI is not enforcement -- this is."""
from __future__ import annotations

from enum import Enum

from protomotions.components.motion_lib import MotionLib, MotionLibConfig

from knockout.eval.soma23_motion import apply_soma23_left_x_sign_correction
from knockout.motion.provenance import read_provenance, sha256_of_file


class CorrectionMode(Enum):
    ON_DISK = "on_disk"
    RUNTIME_ADAPTER = "runtime_adapter"


class MotionAdmissionError(RuntimeError):
    """Raised when a MotionLib fails correction/admission preflight."""


def load_training_motion_lib(
    motion_file: str,
    dof_names: list[str],
    device: str,
    gate_version: str,
    allow_legacy_runtime: bool = False,
    require_admission_passed: bool = True,
) -> tuple[MotionLib, CorrectionMode]:
    provenance = read_provenance(motion_file)

    if provenance is not None:
        if allow_legacy_runtime:
            raise MotionAdmissionError(
                f"{motion_file} is already corrected on disk (provenance present); "
                "do not route it through the legacy runtime adapter (double-correction)."
            )
        actual = sha256_of_file(motion_file)
        if actual != provenance.corrected_digest:
            raise MotionAdmissionError(
                f"corrected digest mismatch for {motion_file}: file={actual} "
                f"provenance={provenance.corrected_digest}"
            )
        if provenance.gate_version != gate_version:
            raise MotionAdmissionError(
                f"gate version mismatch: provenance={provenance.gate_version} "
                f"required={gate_version}"
            )
        if require_admission_passed and not provenance.admission_passed:
            raise MotionAdmissionError(
                f"{motion_file} did not pass admission ({gate_version}); refusing to train."
            )
        lib = MotionLib(config=MotionLibConfig(motion_file=motion_file), device=device)
        return lib, CorrectionMode.ON_DISK

    if not allow_legacy_runtime:
        raise MotionAdmissionError(
            f"{motion_file} has no correction provenance and legacy runtime "
            "correction is not enabled. Correct on disk (knockout.motion."
            "left_x_correction) and attach provenance, or pass allow_legacy_runtime=True "
            "for a known-uncorrected legacy eval artifact."
        )
    lib = MotionLib(config=MotionLibConfig(motion_file=motion_file), device=device)
    apply_soma23_left_x_sign_correction(lib, dof_names)
    return lib, CorrectionMode.RUNTIME_ADAPTER
