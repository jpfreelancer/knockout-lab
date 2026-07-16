"""mimic_stand_rsi_wide is a single-variable variant of mimic_stand_rsi: it widens
the roll component of root_rot_noise to 0.2 rad ([0.2,0.1,0.2]) via the shared
factory, adds no domain randomization, and re-exports the epoch math from
mimic_stand unchanged."""
import argparse

from configs.experiment import mimic_stand as base
from configs.experiment import mimic_stand_rsi_wide as wide
from configs.robot.soma23 import soma23_robot_config


def _configure():
    robot_cfg = soma23_robot_config()
    wide.configure_robot_and_simulator(robot_cfg, None, argparse.Namespace())
    return robot_cfg


def test_reset_noise_widens_roll_to_0p2():
    robot_cfg = _configure()
    assert robot_cfg.reset_noise is not None
    assert list(robot_cfg.reset_noise.root_rot_noise) == [0.2, 0.1, 0.2]


def test_reset_noise_is_orientation_only():
    n = _configure().reset_noise
    assert n.dof_pos_noise == 0.0
    assert n.dof_vel_noise == 0.0
    assert n.root_pos_noise == 0.0
    assert n.root_vel_noise == 0.0
    assert n.root_ang_vel_noise == 0.0


def test_wrapper_still_applies_vendored_contact_bodies():
    import examples.experiments.mimic.mlp as vendored

    baseline = soma23_robot_config()
    vendored.configure_robot_and_simulator(baseline, None, argparse.Namespace())
    assert _configure().contact_bodies == baseline.contact_bodies
    assert _configure().contact_bodies


def test_reexports_epoch_math_from_baseline():
    assert wide.SHORT_PROBE_EPOCHS is base.SHORT_PROBE_EPOCHS
    assert wide.GATE_PROFILE == base.GATE_PROFILE
    assert wide.build_train_overrides is base.build_train_overrides
    assert wide.training_max_steps_for_epochs is base.training_max_steps_for_epochs
