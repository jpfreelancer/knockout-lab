"""The launcher asserts the resolved config yields exactly SHORT_PROBE_EPOCHS
and copies the override + its digest into run artifacts before launching."""
import pytest
from configs.experiment import mimic_stand as exp
from tools.train.launch_stand_short_probe import assert_exact_epochs


def test_assert_exact_epochs_pass():
    num_envs, num_steps, world_size = 1024, 24, 1
    tms = exp.training_max_steps_for_epochs(150, num_envs, num_steps, world_size)
    assert_exact_epochs(tms, num_envs, num_steps, world_size, expected=150)


def test_assert_exact_epochs_mismatch_raises():
    with pytest.raises(AssertionError, match="epochs"):
        assert_exact_epochs(999_999, 1024, 24, 1, expected=150)
