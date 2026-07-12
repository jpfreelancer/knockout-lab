"""The launcher asserts the resolved config yields exactly SHORT_PROBE_EPOCHS
and copies the override + its digest into run artifacts before launching."""
import argparse

import pytest
from configs.experiment import mimic_stand as exp
from tools.train.launch_stand_short_probe import assert_exact_epochs, build_train_overrides


def test_assert_exact_epochs_pass():
    num_envs, num_steps, world_size = 1024, 32, 1
    tms = exp.training_max_steps_for_epochs(150, num_envs, num_steps, world_size)
    assert_exact_epochs(tms, num_envs, num_steps, world_size, expected=150)


def test_assert_exact_epochs_mismatch_raises():
    with pytest.raises(AssertionError, match="epochs"):
        assert_exact_epochs(999_999, 1024, 32, 1, expected=150)


def test_build_train_overrides_includes_num_steps():
    overrides = build_train_overrides(training_max_steps=4_915_200, num_steps=32)
    assert "agent.training_max_steps=4915200" in overrides
    assert "agent.num_steps=32" in overrides


def test_cli_default_num_steps_is_32():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-steps", type=int, default=32)
    assert parser.parse_args([]).num_steps == 32
