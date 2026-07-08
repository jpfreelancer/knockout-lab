"""Result schema and run-folder writer shared by every eval-gate check and
suite. Gate identity is data (the folder name), never encoded in a module,
file, or class name -- see CLAUDE.md "Code named by function only"."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

RUNS_EVAL_ROOT = Path("runs/eval")


@dataclass
class CheckResult:
    """name/passed/backend/evidence/threshold: a green is auditable -- it
    shows what value passed what bound, not just a boolean."""

    name: str
    passed: bool
    backend: str
    evidence: dict[str, Any]
    threshold: dict[str, Any]


@dataclass
class SuiteResult:
    """A suite is a conjunction: overall pass = all checks passed."""

    suite_name: str
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    def add(self, check: CheckResult) -> None:
        self.checks.append(check)

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "passed": self.passed,
            "checks": [asdict(c) for c in self.checks],
        }


def write_run(
    suite_result: SuiteResult, root: Path = RUNS_EVAL_ROOT, extra: dict[str, Any] | None = None
) -> Path:
    """Writes runs/eval/<suite_name>_<timestamp>/result.json. Returns the run dir."""
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = root / f"{suite_result.suite_name}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)

    payload = suite_result.to_dict()
    if extra:
        payload.update(extra)

    (run_dir / "result.json").write_text(json.dumps(payload, indent=2, default=str))
    return run_dir
