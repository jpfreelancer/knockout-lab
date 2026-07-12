"""The single soma23 RobotConfig home (training + eval). MJCF remains the sole
rig truth; this only repairs ProtoMotions' cwd-dependent asset resolution and
does not restate joint counts, limits, or control_info."""
from __future__ import annotations

import contextlib
import os
from pathlib import Path

from protomotions.robot_configs.base import RobotConfig
from protomotions.robot_configs.factory import robot_config as _build_robot_config


@contextlib.contextmanager
def _protomotions_package_root_cwd():
    """RobotConfig.__post_init__ (third_party/ProtoMotions/protomotions/robot_configs/base.py)
    resolves its MJCF asset path via RobotAssetConfig.asset_root, a relative
    string ("protomotions/data/assets") resolved against the process's
    current working directory -- not the installed package's own location.
    Temporarily cd's into the ProtoMotions checkout root, derived from
    protomotions.__file__ (never a hardcoded path), so RobotConfig
    construction succeeds regardless of the caller's cwd. Restores the
    original cwd even on error."""
    import protomotions

    protomotions_root = Path(protomotions.__file__).resolve().parent.parent
    previous_cwd = os.getcwd()
    os.chdir(protomotions_root)
    try:
        yield
    finally:
        os.chdir(previous_cwd)


def soma23_robot_config(**updates) -> RobotConfig:
    """The single place knockout constructs a soma23 RobotConfig.

    Two cwd-dependent asset lookups exist in the vendored checkout: (1)
    RobotConfig.__post_init__ parses the MJCF for KinematicInfo immediately
    at construction time, and (2) GenesisSimulator separately re-resolves
    robot_config.asset.asset_root/asset_file_name when it later loads the
    same MJCF into the physics scene. This function fixes both in one place:
    it constructs the config inside the cwd-fix context manager (covers #1),
    then rewrites asset_root to an absolute path (covers #2 and any other
    later consumer, e.g. the MuJoCo render oracle), so the returned config is
    safe to use regardless of the calling process's cwd from then on.
    """
    import protomotions

    with _protomotions_package_root_cwd():
        robot_cfg = _build_robot_config("soma23", **updates)

    protomotions_root = Path(protomotions.__file__).resolve().parent.parent
    robot_cfg.asset.asset_root = str(protomotions_root / robot_cfg.asset.asset_root)
    return robot_cfg


def mjcf_path_from_robot_config(robot_config: RobotConfig) -> str:
    """The one place that joins RobotAssetConfig's root/file-name fields into
    a path -- soma23_robot_config() already rewrites asset_root to an
    absolute path, so this is safe regardless of the calling process's cwd."""
    return os.path.join(robot_config.asset.asset_root, robot_config.asset.asset_file_name)
