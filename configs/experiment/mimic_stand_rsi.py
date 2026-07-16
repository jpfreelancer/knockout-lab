"""Init-orientation RSI variant of the plain-Mimic stand experiment.

Single-variable change vs mimic_stand: adds root-orientation reset noise
(reset_noise.root_rot_noise=[roll, pitch, yaw] rad). Everything else — reward
recipe, epoch math, gate profile, env/agent config — is the baseline verbatim.
No domain randomization (see spec: orientation-only to keep the single-variable
read of the recovery-margin basin).
"""
from __future__ import annotations

import argparse

from examples.experiments.mimic.mlp import (
    configure_robot_and_simulator as _vendored_configure,
)
from protomotions.robot_configs.base import RobotConfig
from protomotions.simulator.base_simulator.config import (
    RobotNoiseConfig,
    SimulatorConfig,
)

from configs.experiment.mimic_stand import (  # noqa: F401  (re-exported for train_agent + launcher)
    EVAL_METRICS_EVERY,
    GATE_PROFILE,
    SHORT_PROBE_EPOCHS,
    agent_config,
    apply_inference_overrides,
    build_train_overrides,
    env_config,
    motion_lib_config,
    scene_lib_config,
    terrain_config,
    training_max_steps_for_epochs,
)

# [roll, pitch, yaw] radians. Matches the BeyondMimic reference root_rot_noise
# (mlp_bm_l2c2.py). Orientation-only by design — see spec deviation note.
STAND_INIT_ROOT_ROT_NOISE = [0.1, 0.1, 0.2]


def make_configure_robot_and_simulator(root_rot_noise):
    """Factory: vendored plain-Mimic robot/sim config, plus orientation-only RSI
    at the given root_rot_noise ([roll, pitch, yaw] rad)."""

    def _configure(
        robot_cfg: RobotConfig,
        simulator_cfg: SimulatorConfig,
        args: argparse.Namespace,
    ) -> None:
        _vendored_configure(robot_cfg, simulator_cfg, args)
        robot_cfg.reset_noise = RobotNoiseConfig(root_rot_noise=list(root_rot_noise))

    return _configure


configure_robot_and_simulator = make_configure_robot_and_simulator(
    STAND_INIT_ROOT_ROT_NOISE
)
