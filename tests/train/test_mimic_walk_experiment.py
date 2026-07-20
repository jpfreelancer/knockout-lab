import argparse
import numpy as np
from configs.experiment import mimic_walk


def test_selects_locomotion_gate_profile():
    assert mimic_walk.GATE_PROFILE == "locomotion_readiness_v1"


def test_reexports_beyondmimic_recipe_symbols_verbatim():
    from examples.experiments.mimic import mlp_bm_l2c2
    assert mimic_walk.agent_config is mlp_bm_l2c2.agent_config
    assert mimic_walk.env_config is mlp_bm_l2c2.env_config
    assert mimic_walk.configure_robot_and_simulator is mlp_bm_l2c2.configure_robot_and_simulator
    assert mimic_walk.apply_inference_overrides is mlp_bm_l2c2.apply_inference_overrides


def test_probe_runtime_reexported_not_redefined():
    from configs.experiment import probe_runtime as rt
    assert mimic_walk.training_max_steps_for_epochs is rt.training_max_steps_for_epochs
    assert mimic_walk.build_train_overrides is rt.build_train_overrides
    assert mimic_walk.SHORT_PROBE_EPOCHS == rt.SHORT_PROBE_EPOCHS


def test_terrain_proportions_are_ndarray():
    tc = mimic_walk.terrain_config(argparse.Namespace())
    assert isinstance(tc.terrain_proportions, np.ndarray)
