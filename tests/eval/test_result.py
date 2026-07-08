import json

from knockout.eval.result import CheckResult, SuiteResult, write_run


def test_suite_result_passed_is_conjunction_of_checks():
    passing = CheckResult(name="a", passed=True, backend="none", evidence={}, threshold={})
    failing = CheckResult(name="b", passed=False, backend="none", evidence={}, threshold={})

    all_pass = SuiteResult(suite_name="s")
    all_pass.add(passing)
    assert all_pass.passed is True

    one_fail = SuiteResult(suite_name="s")
    one_fail.add(passing)
    one_fail.add(failing)
    assert one_fail.passed is False


def test_write_run_creates_named_folder_with_valid_json(tmp_path):
    result = SuiteResult(suite_name="clip_admission")
    result.add(
        CheckResult(name="a", passed=True, backend="genesis", evidence={"x": 1.0}, threshold={"x": 2.0})
    )

    run_dir = write_run(result, root=tmp_path / "eval")

    assert run_dir.parent == tmp_path / "eval"
    assert run_dir.name.startswith("clip_admission_")
    payload = json.loads((run_dir / "result.json").read_text())
    assert payload["passed"] is True
    assert payload["checks"][0]["name"] == "a"


def test_write_run_includes_extra_fields(tmp_path):
    result = SuiteResult(suite_name="clip_admission")
    result.add(CheckResult(name="a", passed=False, backend="genesis", evidence={}, threshold={}))

    run_dir = write_run(result, root=tmp_path / "eval", extra={"motion_file": "walk.pt"})

    payload = json.loads((run_dir / "result.json").read_text())
    assert payload["motion_file"] == "walk.pt"
    assert payload["passed"] is False
