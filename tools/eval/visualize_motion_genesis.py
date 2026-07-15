"""Launch NVIDIA's own kinematic MotionLib visualizer against the Genesis backend.

`examples/motion_libs_visualizer.py` in the vendored ProtoMotions checkout
hardcodes its `--simulator` CLI choices to isaacgym/isaaclab/newton, but the
underlying simulator factory (`protomotions.simulator.factory`) already
supports `genesis` and `mujoco`, and `import_simulator_before_torch` is a
no-op for both `newton` and `genesis` (only isaacgym/isaaclab need special
import-before-torch handling). So we pass `--simulator newton` through the
vendored script's own argparse (a valid, harmless placeholder), then
monkey-patch `args.simulator = "genesis"` immediately after import -- before
`main()` builds the simulator -- so this project's real training backend is
used, unlike isaacgym/isaaclab, which aren't installed here.

Purely kinematic zero-torque replay of `dof_pos` from the motion file --
no trained policy involved, so it cannot exhibit the "falls over" symptom
that trained-policy inference on other backends showed.

Usage (from repo root, with .venv_wsl activated):
    python tools/eval/visualize_motion_genesis.py \
        --motion_files third_party/ProtoMotions/data/motion_for_trackers/soma23_bones_seed_mini.pt
"""

import argparse
import os
import sys

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
PROTOMOTIONS_ROOT = os.path.join(REPO_ROOT, "third_party", "ProtoMotions")

parser = argparse.ArgumentParser()
parser.add_argument("--motion_files", type=str, nargs="+", required=True)
parser.add_argument("--headless", action="store_true", default=False)
parser.add_argument("--playback_speed", type=float, default=0.4)
cli_args = parser.parse_args()

motion_files_abs = [os.path.abspath(f) for f in cli_args.motion_files]

sys.argv = [
    sys.argv[0],
    "--motion_files",
    *motion_files_abs,
    "--simulator",
    "newton",  # harmless placeholder choice; import_simulator_before_torch no-ops for it, same as genesis
    "--robot",
    "soma23",
    "--playback_speed",
    str(cli_args.playback_speed),
]
if cli_args.headless:
    sys.argv.append("--headless")

os.chdir(PROTOMOTIONS_ROOT)
sys.path.insert(0, PROTOMOTIONS_ROOT)
sys.path.insert(0, os.path.join(PROTOMOTIONS_ROOT, "examples"))
sys.path.insert(0, REPO_ROOT)

import inspect  # noqa: E402

# knockout/eval/harness.py already documents and fixes this exact bug
# (GenesisSimulator._get_simulator_bodies_contact_buf returns a raw Tensor,
# but its only caller unconditionally calls .convert_to_common() on it,
# which only RobotState has) -- reuse that fix rather than re-deriving it.
from knockout.eval.harness import _patch_genesis_contact_buf_return_type, soma23_robot_config  # noqa: E402
from knockout.eval.soma23_motion import apply_soma23_left_x_sign_correction  # noqa: E402
from knockout.motion.provenance import read_provenance  # noqa: E402

_patch_genesis_contact_buf_return_type()

import motion_libs_visualizer as mlv  # noqa: E402

from protomotions.components.motion_lib import MotionLib  # noqa: E402

_real_motion_lib_init = MotionLib.__init__


def _motion_lib_init_with_soma23_sign_fix(self, *args, **kwargs):
    _real_motion_lib_init(self, *args, **kwargs)
    if mlv.args.robot != "soma23":
        return
    motion_file = kwargs["config"].motion_file if "config" in kwargs else args[0].motion_file
    if read_provenance(motion_file) is not None:
        # Already corrected on disk (has a provenance sidecar) -- applying the
        # runtime adapter here too would double-correct (negate the 8 left-_x
        # DOFs twice, re-introducing the exact bug the on-disk fix removes).
        # See knockout/motion/factory.py for the training/eval-side version of
        # this same exactly-once-correction guard.
        return
    dof_names = soma23_robot_config().kinematic_info.dof_names
    apply_soma23_left_x_sign_correction(self, dof_names)


MotionLib.__init__ = _motion_lib_init_with_soma23_sign_fix

mlv.args.simulator = "genesis"

_real_get_class = mlv.get_class


def _construct_flat_terrain(num_envs):
    """GenesisSimulator._add_terrain() dereferences `self.terrain.config` -- it
    has no None-terrain path (unlike isaacgym/isaaclab/newton, which is why
    mlv.py hardcodes `terrain = None`). The dataclass-default TerrainConfig is
    already all-flat (terrain_proportions=[0,...,0,1.0]), which makes
    _add_terrain take its default-plane branch."""
    import numpy as np

    from protomotions.components.terrains.config import TerrainConfig
    from protomotions.utils.component_builder import build_terrain_from_config

    terrain = build_terrain_from_config(TerrainConfig(), num_envs, "cpu")
    # GenesisSimulator._add_terrain() calls .sum() on terrain_proportions,
    # which assumes a numpy array; other simulators/hydra normally do this
    # conversion upstream, but our standalone construction skips that step.
    terrain.config.terrain_proportions = np.array(terrain.config.terrain_proportions)
    return terrain


def _get_class_dropping_unsupported_kwargs(target):
    """GenesisSimulator.__init__ has no `custom_key_handlers` param (unlike
    isaacgym/isaaclab/newton) -- drop kwargs the resolved class doesn't accept
    rather than passing them through unconditionally. Also substitute a real
    flat Terrain for Genesis, which requires one (see _construct_flat_terrain)."""
    resolved_cls = _real_get_class(target)
    accepted_params = set(inspect.signature(resolved_cls.__init__).parameters)

    def _construct(**kwargs):
        filtered = {k: v for k, v in kwargs.items() if k in accepted_params}
        if resolved_cls.__name__ == "GenesisSimulator" and filtered.get("terrain") is None:
            filtered["terrain"] = _construct_flat_terrain(filtered["config"].num_envs)
        return resolved_cls(**filtered)

    return _construct


mlv.get_class = _get_class_dropping_unsupported_kwargs

_real_create_checkerboard_ground = mlv.create_checkerboard_ground


def _create_checkerboard_ground_skip_for_genesis(num_envs, device, simulator_type):
    """GenesisSimulator asserts scene_lib.num_scenes() == 0 -- it has no support
    for spawning scene objects (unlike isaacgym/isaaclab/newton) -- so hand it
    an empty SceneLib and let Genesis use its own default ground plane."""
    if simulator_type == "genesis":
        return mlv.SceneLib.empty(num_envs=num_envs, device=device)
    return _real_create_checkerboard_ground(num_envs, device, simulator_type)


mlv.create_checkerboard_ground = _create_checkerboard_ground_skip_for_genesis

if __name__ == "__main__":
    mlv.main()
