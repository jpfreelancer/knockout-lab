from configs.experiment import probe_runtime as rt


def test_epoch_math_is_exact_inverse():
    tms = rt.training_max_steps_for_epochs(500, 1024, 32, 1)
    assert tms // 1024 // 32 == 500


def test_build_overrides_default_still_short_probe():
    ov = rt.build_train_overrides(1024, 32, 1)
    expected = rt.training_max_steps_for_epochs(rt.SHORT_PROBE_EPOCHS, 1024, 32, 1)
    assert f"agent.training_max_steps={expected}" in ov


def test_build_overrides_accepts_explicit_epochs():
    ov = rt.build_train_overrides(1024, 32, 1, epochs=5000)
    assert "agent.training_max_steps=163840000" in ov
    assert "agent.num_steps=32" in ov
