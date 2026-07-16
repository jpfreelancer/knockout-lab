"""Roll-widen variant of the orientation-RSI stand experiment.

Single-variable change vs mimic_stand_rsi: the roll component of
reset_noise.root_rot_noise 0.1 -> 0.2 rad ([0.2, 0.1, 0.2]), to extend the roll
recovery-margin basin to +-10deg. Everything else -- recipe, epoch math, gate
profile, env/agent config -- is the baseline verbatim, via the shared factory.
No domain randomization.
"""
from __future__ import annotations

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
from configs.experiment.mimic_stand_rsi import make_configure_robot_and_simulator

# [roll, pitch, yaw] radians. Roll widened 0.1 -> 0.2 (±11.5°) to cover the ±10°
# margin kick; pitch/yaw unchanged from mimic_stand_rsi. See spec deviation note.
STAND_INIT_ROOT_ROT_NOISE_WIDE = [0.2, 0.1, 0.2]

configure_robot_and_simulator = make_configure_robot_and_simulator(
    STAND_INIT_ROOT_ROT_NOISE_WIDE
)
