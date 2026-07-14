"""mimic_stand_rsi is a single-variable variant of the plain-Mimic stand recipe:
it wraps the vendored configure_robot_and_simulator and adds orientation-only
reset_noise (root_rot_noise=[0.1,0.1,0.2]), no domain randomization, and
re-exports the epoch math from mimic_stand unchanged."""
import argparse

from configs.experiment import mimic_stand as base
from configs.experiment import mimic_stand_rsi as rsi
from configs.robot.soma23 import soma23_robot_config


def _configure():
    robot_cfg = soma23_robot_config()
    # Neither the vendored plain recipe nor the RSI wrapper reads simulator_cfg.
    rsi.configure_robot_and_simulator(robot_cfg, None, argparse.Namespace())
    return robot_cfg


def test_reset_noise_is_orientation_at_reference_magnitude():
    robot_cfg = _configure()
    assert robot_cfg.reset_noise is not None
    assert list(robot_cfg.reset_noise.root_rot_noise) == [0.1, 0.1, 0.2]


def test_reset_noise_is_orientation_only():
    robot_cfg = _configure()
    n = robot_cfg.reset_noise
    assert n.dof_pos_noise == 0.0
    assert n.dof_vel_noise == 0.0
    assert n.root_pos_noise == 0.0
    assert n.root_vel_noise == 0.0
    assert n.root_ang_vel_noise == 0.0


def test_wrapper_still_applies_vendored_contact_bodies():
    import argparse as ap
    import examples.experiments.mimic.mlp as vendored

    baseline = soma23_robot_config()
    vendored.configure_robot_and_simulator(baseline, None, ap.Namespace())
    rsi_cfg = _configure()
    # update_fields resolves aliases to body names; compare against vendored output.
    assert rsi_cfg.contact_bodies == baseline.contact_bodies
    assert rsi_cfg.contact_bodies  # foot contact bodies must be set


def test_reexports_epoch_math_from_baseline():
    assert rsi.SHORT_PROBE_EPOCHS is base.SHORT_PROBE_EPOCHS
    assert rsi.GATE_PROFILE == base.GATE_PROFILE
    assert rsi.build_train_overrides is base.build_train_overrides
    assert rsi.training_max_steps_for_epochs is base.training_max_steps_for_epochs


def test_does_not_mutate_baseline_configure():
    # Baseline configure_robot_and_simulator must stay the vendored function.
    import examples.experiments.mimic.mlp as vendored

    assert base.configure_robot_and_simulator is vendored.configure_robot_and_simulator
    assert rsi.configure_robot_and_simulator is not vendored.configure_robot_and_simulator


def test_factory_yields_reference_magnitude():
    import argparse as ap

    configure = rsi.make_configure_robot_and_simulator([0.1, 0.1, 0.2])
    robot_cfg = soma23_robot_config()
    configure(robot_cfg, None, ap.Namespace())
    assert list(robot_cfg.reset_noise.root_rot_noise) == [0.1, 0.1, 0.2]
    assert robot_cfg.reset_noise.dof_pos_noise == 0.0


def test_module_configure_is_built_from_factory_reference_value():
    assert list(rsi.STAND_INIT_ROOT_ROT_NOISE) == [0.1, 0.1, 0.2]
