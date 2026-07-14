"""The experiment module owns SHORT_PROBE_EPOCHS, derives training_max_steps and
train overrides from it, selects (not defines) a gate profile, and reuses the plain
Mimic recipe verbatim including configure_robot_and_simulator."""
import importlib
from configs.experiment import mimic_stand as exp


def test_short_probe_epochs_is_positive():
    assert exp.SHORT_PROBE_EPOCHS > 0


def test_eval_metrics_every_fires_during_probe():
    assert exp.EVAL_METRICS_EVERY <= exp.SHORT_PROBE_EPOCHS


def test_build_train_overrides_matches_epochs():
    overrides = exp.build_train_overrides(num_envs=1024, num_steps=32)
    tms = exp.training_max_steps_for_epochs(exp.SHORT_PROBE_EPOCHS, 1024, 32, 1)
    assert f"agent.training_max_steps={tms}" in overrides
    assert "agent.num_steps=32" in overrides
    assert f"agent.evaluator.eval_metrics_every={exp.EVAL_METRICS_EVERY}" in overrides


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
