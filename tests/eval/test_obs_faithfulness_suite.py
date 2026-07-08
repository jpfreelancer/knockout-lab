from knockout.eval.suites.obs_faithfulness import run_obs_faithfulness


def test_obs_faithfulness_suite_passes_on_real_genesis_backend(tmp_path):
    result = run_obs_faithfulness(run_root=tmp_path)

    assert result.passed, [c for c in result.checks if not c.passed]
