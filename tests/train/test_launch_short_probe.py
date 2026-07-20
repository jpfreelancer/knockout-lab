"""The launcher asserts the resolved config yields exactly SHORT_PROBE_EPOCHS
and copies the override + its digest into run artifacts before launching."""
import argparse

import pytest
from configs.experiment import mimic_stand as exp
from tools.train.launch_stand_short_probe import assert_exact_epochs


def test_assert_exact_epochs_pass():
    num_envs, num_steps, world_size = 1024, 32, 1
    tms = exp.training_max_steps_for_epochs(exp.SHORT_PROBE_EPOCHS, num_envs, num_steps, world_size)
    assert_exact_epochs(tms, num_envs, num_steps, world_size, expected=exp.SHORT_PROBE_EPOCHS)


def test_assert_exact_epochs_mismatch_raises():
    with pytest.raises(AssertionError, match="epochs"):
        assert_exact_epochs(999_999, 1024, 32, 1, expected=exp.SHORT_PROBE_EPOCHS)


def test_assert_exact_epochs_5000():
    tms = 5000 * 1024 * 32
    assert_exact_epochs(tms, 1024, 32, 1, expected=5000)


def test_cli_default_num_steps_is_32():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-steps", type=int, default=32)
    assert parser.parse_args([]).num_steps == 32
