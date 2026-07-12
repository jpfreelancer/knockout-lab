"""The experiment module derives training_max_steps for exactly
SHORT_PROBE_EPOCHS, selects (not defines) a gate profile, and reuses the plain
Mimic recipe verbatim including configure_robot_and_simulator."""
import importlib
from configs.experiment import mimic_stand as exp
from knockout.eval.gate_profiles import get_profile


def test_short_probe_epochs_matches_profile():
    assert exp.SHORT_PROBE_EPOCHS == get_profile(exp.GATE_PROFILE).short_probe_epochs == 150


def test_training_max_steps_yields_exact_epochs():
    num_envs, num_steps, world_size = 1024, 24, 1
    tms = exp.training_max_steps_for_epochs(exp.SHORT_PROBE_EPOCHS, num_envs, num_steps, world_size)
    assert tms // (num_envs * world_size) // num_steps == exp.SHORT_PROBE_EPOCHS


def test_reexports_plain_mimic_recipe():
    vendored = importlib.import_module("examples.experiments.mimic.mlp")
    assert exp.env_config is vendored.env_config
    assert exp.agent_config is vendored.agent_config
    assert exp.configure_robot_and_simulator is vendored.configure_robot_and_simulator


def test_gate_profile_is_selected_not_redefined():
    assert isinstance(exp.GATE_PROFILE, str)
