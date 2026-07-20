"""Load a ProtoMotions checkpoint for MimicEvaluator / mean-action rollout."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


def _absolute_robot_asset_paths(robot_config):
    """Frozen inference configs store cwd-relative asset_root; Genesis needs absolute."""
    import protomotions

    protomotions_root = Path(protomotions.__file__).resolve().parent.parent
    if not Path(robot_config.asset.asset_root).is_absolute():
        robot_config.asset.asset_root = str(protomotions_root / robot_config.asset.asset_root)
    return robot_config


def default_eval_out_path(checkpoint: Path, eval_root: Path | None = None) -> Path:
    run_id = checkpoint.resolve().parent.name
    root = eval_root if eval_root is not None else Path("runs/eval")
    return root / run_id / "deterministic_eval.json"


def assert_simulator_is_genesis(simulator: str) -> None:
    if simulator != "genesis":
        raise ValueError(f"simulator must be genesis, got {simulator!r}")


def write_deterministic_eval_json(
    out: Path,
    *,
    evaluation_log: dict[str, float],
    evaluated_score: float | None,
    num_eval_items: int,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "evaluation_log": {k: float(v) for k, v in evaluation_log.items()},
        "evaluated_score": None if evaluated_score is None else float(evaluated_score),
        "num_eval_items": int(num_eval_items),
        "metadata": metadata,
    }
    out.write_text(json.dumps(payload, indent=2))
    return payload


@dataclass(frozen=True)
class InferencePaths:
    checkpoint: Path
    resolved_configs_inference: Path
    run_dir: Path


def resolve_inference_paths(checkpoint: Path) -> InferencePaths:
    checkpoint = checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    run_dir = checkpoint.parent
    configs = run_dir / "resolved_configs_inference.pt"
    if not configs.is_file():
        raise FileNotFoundError(
            f"resolved_configs_inference.pt missing beside checkpoint: {configs}"
        )
    return InferencePaths(
        checkpoint=checkpoint,
        resolved_configs_inference=configs,
        run_dir=run_dir,
    )


def load_inference_agent(
    checkpoint: Path,
    *,
    simulator: str = "genesis",
    num_envs: int | None = None,
    motion_file: str | None = None,
    headless: bool = True,
):
    """Mirrors third_party/ProtoMotions/protomotions/inference_agent.py load path.

    Returns (agent, env, fabric). Caller must shut down the simulator.
    """
    from lightning.fabric import Fabric
    from protomotions.agents.base_agent.agent import BaseAgent
    from protomotions.envs.base_env.env import BaseEnv
    from protomotions.simulator.base_simulator.utils import convert_friction_for_simulator
    from protomotions.utils.component_builder import build_all_components
    from protomotions.utils.fabric_config import FabricConfig
    from protomotions.utils.hydra_replacement import get_class

    assert_simulator_is_genesis(simulator)
    if simulator == "genesis":
        from knockout.protomotions_ext.genesis_runtime import ensure_genesis_integration

        ensure_genesis_integration()
    paths = resolve_inference_paths(checkpoint)
    resolved = torch.load(
        paths.resolved_configs_inference, map_location="cpu", weights_only=False
    )
    robot_config = _absolute_robot_asset_paths(resolved["robot"])
    simulator_config = resolved["simulator"]
    terrain_config = resolved.get("terrain")
    scene_lib_config = resolved["scene_lib"]
    motion_lib_config = resolved["motion_lib"]
    env_config = resolved["env"]
    agent_config = resolved["agent"]

    if num_envs is not None:
        simulator_config.num_envs = num_envs
    if motion_file is not None:
        motion_lib_config.motion_file = motion_file
    simulator_config.headless = headless

    fabric_config = FabricConfig(
        accelerator="gpu",
        devices=1,
        num_nodes=1,
        loggers=[],
        callbacks=[],
    )
    fabric = Fabric(**fabric_config.as_kwargs())
    fabric.launch()

    terrain_config, simulator_config = convert_friction_for_simulator(
        terrain_config, simulator_config
    )
    components = build_all_components(
        terrain_config=terrain_config,
        scene_lib_config=scene_lib_config,
        motion_lib_config=motion_lib_config,
        simulator_config=simulator_config,
        robot_config=robot_config,
        device=fabric.device,
        save_dir=None,
    )
    EnvClass = get_class(env_config._target_)
    env: BaseEnv = EnvClass(
        config=env_config,
        robot_config=robot_config,
        device=fabric.device,
        terrain=components["terrain"],
        scene_lib=components["scene_lib"],
        motion_lib=components["motion_lib"],
        simulator=components["simulator"],
    )
    AgentClass = get_class(agent_config._target_)
    agent: BaseAgent = AgentClass(
        config=agent_config,
        env=env,
        fabric=fabric,
        root_dir=paths.run_dir,
    )
    agent.setup()
    agent.load(str(paths.checkpoint), load_env=False, load_training_state=False)
    return agent, env, fabric


def run_full_eval(agent) -> tuple[dict, float | None, int]:
    agent.evaluator.eval_count = 0
    return agent.evaluator.evaluate()


def shutdown_env(env) -> None:
    if hasattr(env.simulator, "shutdown"):
        env.simulator.shutdown()


@dataclass
class PoseTrajectory:
    root_pos: torch.Tensor
    root_rot: torch.Tensor
    dof_pos: torch.Tensor


def stack_pose_trajectory(
    root_pos_frames: list[torch.Tensor],
    root_rot_frames: list[torch.Tensor],
    dof_pos_frames: list[torch.Tensor],
) -> PoseTrajectory:
    return PoseTrajectory(
        root_pos=torch.stack([p.detach().cpu() for p in root_pos_frames]),
        root_rot=torch.stack([r.detach().cpu() for r in root_rot_frames]),
        dof_pos=torch.stack([d.detach().cpu() for d in dof_pos_frames]),
    )


@torch.no_grad()
def record_mean_action_poses(agent, max_steps: int) -> PoseTrajectory:
    """Finite deterministic rollout; records COMMON root/dof after each step."""
    agent.eval()
    env = agent.env
    root_pos_frames: list[torch.Tensor] = []
    root_rot_frames: list[torch.Tensor] = []
    dof_pos_frames: list[torch.Tensor] = []

    obs, _ = env.reset()
    agent.pre_collect_step(0)
    obs = agent.add_agent_info_to_obs(obs)
    obs_td = agent.obs_dict_to_tensordict(obs)

    for step_idx in range(max_steps):
        model_outs = agent.model(obs_td)
        actions = model_outs.get("mean_action", model_outs.get("action"))
        obs, _rewards, _dones, _terminated, _extras = env.step(actions)
        agent.pre_collect_step(step_idx + 1)
        obs = agent.add_agent_info_to_obs(obs)
        obs_td = agent.obs_dict_to_tensordict(obs)

        root = env.simulator.get_root_state()
        dof = env.simulator.get_dof_state()
        root_pos_frames.append(root.root_pos[0].clone())
        root_rot_frames.append(root.root_rot[0].clone())
        dof_pos_frames.append(dof.dof_pos[0].clone())

    return stack_pose_trajectory(root_pos_frames, root_rot_frames, dof_pos_frames)
