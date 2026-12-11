# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with Instinct-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import math
import multiprocessing as mp
import os
import sys
import subprocess
from pathlib import Path


# The project is commonly run from the IsaacLab conda environment while a few
# motion-reference dependencies are installed in uv's archive cache.  Make the
# documented direct-python training command resolve those packages consistently.
UV_ARCHIVE_ROOT = Path(os.environ.get("UV_ARCHIVE_ROOT", "~/.cache/uv/archive-v0")).expanduser()


def _add_cached_package(package_name: str) -> None:
    if not UV_ARCHIVE_ROOT.is_dir():
        return
    for candidate in sorted(UV_ARCHIVE_ROOT.iterdir()):
        if (candidate / package_name).is_dir():
            candidate_text = str(candidate)
            if candidate_text not in sys.path:
                sys.path.insert(0, candidate_text)
            return


for _package_name in ("pytorch_seed", "arm_pytorch_utilities", "pytorch_kinematics"):
    _add_cached_package(_package_name)

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip


# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with Instinct-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--logroot", type=str, default=None, help="Override default log root path, typically `log/instinct_rl/`."
)
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument(
    "--distributed",
    action="store_true",
    default=False,
    help="Enable distributed training. No need to add manually, it will be set automatically in the script.",
)
parser.add_argument(
    "--local-rank",
    type=int,
    help="Local rank for distributed training. No need to add manually, it will be set automatically in the script.",
)
parser.add_argument("--debug", action="store_true", default=False, help="Enable debug mode.")
parser.add_argument(
    "--algorithm",
    "--algo",
    dest="algorithm",
    choices=("ppo", "flashsac"),
    default="ppo",
    help="Training algorithm. PPO/WasabiPPO remains the default; use flashsac explicitly for off-policy training.",
)
# train.py specific arguments
parser.add_argument("--cprofile", action="store_true", default=False, help="Enable cProfile.")
# append Instinct-RL cli arguments
cli_args.add_instinct_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if "LOCAL_RANK" in os.environ:
    args_cli.distributed = True

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import torch
import torch.distributed as dist
from datetime import datetime

from instinct_rl.runners import OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

from instinctlab.algorithms.flash_sac import FlashSACRunner
from instinctlab.utils.wrappers import InstinctRlVecEnvWrapper
from instinctlab.utils.wrappers.instinct_rl import InstinctRlOnPolicyRunnerCfg

# wait for attach if in debug mode
if args_cli.debug:
    # import typing; typing.TYPE_CHECKING = True
    import debugpy

    ip_address = ("0.0.0.0", 6789)
    print("Process: " + " ".join(sys.argv[:]))
    print("Is waiting for attach at address: %s:%d" % ip_address, flush=True)
    debugpy.listen(ip_address)
    debugpy.wait_for_client()
    debugpy.breakpoint()

# Import extensions to set up environment tasks
import instinctlab.tasks  # noqa: F401

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


# set affinity of in multiprocessing
def auto_affinity():
    rank = int(os.environ["RANK"])  # Get rank assigned by torch
    num_cores = mp.cpu_count() // torch.cuda.device_count()
    core_range = range(rank * num_cores, (rank + 1) * num_cores)
    core_mask = ",".join(map(str, core_range))
    os.system(f"taskset -cp {core_mask} {os.getpid()}")
    print("Affinity auto updated to:", core_mask, "for rank:", rank)


agent_cfg_entry_point = (
    "flash_sac_cfg_entry_point" if args_cli.algorithm == "flashsac" else "instinct_rl_cfg_entry_point"
)


@hydra_task_config(args_cli.task, agent_cfg_entry_point)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: InstinctRlOnPolicyRunnerCfg):
    """Train with Instinct-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_instinct_rl_cfg(agent_cfg, args_cli)
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
        if args_cli.algorithm == "flashsac":
            # FlashSAC is off-policy: changing only the number of parallel
            # environments changes both replay memory and the update-to-data
            # ratio. Preserve the task-tuned replay capacity, warm-up sample
            # count, and critic UTD when --num_envs overrides the default.
            configured_num_envs = int(agent_cfg.num_envs)
            replay_capacity = int(agent_cfg.replay_buffer_steps) * configured_num_envs
            learning_start_transitions = int(agent_cfg.learning_starts) * configured_num_envs
            critic_utd = (
                int(agent_cfg.updates_per_step) * int(agent_cfg.batch_size) / configured_num_envs
            )
            agent_cfg.num_envs = args_cli.num_envs
            agent_cfg.replay_buffer_steps = max(
                1, math.ceil(replay_capacity / agent_cfg.num_envs)
            )
            agent_cfg.learning_starts = max(
                1, math.ceil(learning_start_transitions / agent_cfg.num_envs)
            )
            agent_cfg.updates_per_step = max(
                1, math.ceil(critic_utd * agent_cfg.num_envs / int(agent_cfg.batch_size))
            )
            effective_utd = (
                agent_cfg.updates_per_step * int(agent_cfg.batch_size) / agent_cfg.num_envs
            )
            print(
                "[INFO] FlashSAC parallelism scaled for "
                f"{agent_cfg.num_envs} environments: "
                f"replay_steps={agent_cfg.replay_buffer_steps}, "
                f"learning_starts={agent_cfg.learning_starts}, "
                f"updates_per_step={agent_cfg.updates_per_step}, "
                f"critic_UTD={effective_utd:.2f}."
            )
    elif args_cli.algorithm == "flashsac":
        env_cfg.scene.num_envs = agent_cfg.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # prepare configs for distributed training
    if "LOCAL_RANK" in os.environ:
        if args_cli.algorithm == "flashsac":
            raise ValueError("FlashSAC currently supports single-GPU training only; do not use --distributed.")
        dist.init_process_group(
            backend="nccl",
            rank=app_launcher.local_rank,
            world_size=int(os.getenv("WORLD_SIZE", 1)),
        )
        auto_affinity()
        local_rank, world_size = dist.get_rank(), dist.get_world_size()
        env_cfg.seed += local_rank
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"
        print(
            f"[INFO] Distributed training with rank: {local_rank}, world size: {world_size}, rank: {os.environ['RANK']}"
        )

    # specify directory for logging experiments
    if args_cli.logroot is None:
        log_root_path = os.path.join("logs", "instinct_rl", agent_cfg.experiment_name)
        log_root_path = os.path.abspath(log_root_path)
    else:
        log_root_path = args_cli.logroot

    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y%m%d_%H%M%S")
    if getattr(env_cfg, "run_name", None):
        log_dir += f"_{env_cfg.run_name}"
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
        for h_args in hydra_args:
            log_dir += "_"
            log_dir += h_args.split("=")[0].split(".")[-1]
            log_dir += "-"
            log_dir += h_args.split("=")[1]
    log_dir = os.path.join(log_root_path, log_dir)

    if agent_cfg.resume:
        if os.path.isabs(agent_cfg.load_run):
            resume_path = get_checkpoint_path(
                os.path.dirname(agent_cfg.load_run),
                os.path.basename(agent_cfg.load_run),
                agent_cfg.load_checkpoint,
            )  # type: ignore
        else:
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO] Resuming experiment from directory: {resume_path}")
        resume_run_name = os.path.basename(os.path.dirname(resume_path))
        log_dir += f"_from{resume_run_name.split('_')[0]}_{resume_run_name.split('_')[1]}"

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for instinct-rl
    env = InstinctRlVecEnvWrapper(env)

    # create runner from instinct-rl
    if args_cli.algorithm == "flashsac":
        runner = FlashSACRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    else:
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    # Instinct-RL cannot inspect an unborn Git branch (e.g. a fresh extraction).
    git_check = subprocess.run(
        ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "--verify", "HEAD"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
    )
    if git_check.returncode == 0:
        runner.add_git_repo_to_log(__file__)
    # load the checkpoint
    if agent_cfg.resume:
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        runner.load(resume_path)
        # PPO checkpoints restore the optimizer param-group LR, but the
        # algorithm's separate ``learning_rate`` scalar is not part of the
        # checkpoint.  The adaptive scheduler consults that scalar before the
        # first resumed gradient step, so leaving it at the config default
        # would overwrite the restored LR (1e-3 versus 7.59e-5 in the current
        # YmbotE checkpoint).
        algorithm = getattr(runner, "alg", None)
        optimizer = getattr(algorithm, "optimizer", None)
        if (
            algorithm is not None
            and optimizer is not None
            and hasattr(algorithm, "learning_rate")
            and optimizer.param_groups
        ):
            restored_learning_rate = float(optimizer.param_groups[0]["lr"])
            algorithm.learning_rate = restored_learning_rate
            print(f"[INFO]: Restored policy learning rate: {restored_learning_rate:.8g}")
        # A policy may define a checkpoint-compatible safety hook.  The
        # YmbotE AMP fine-tune policy uses it to clamp per-joint exploration
        # noise before the first rollout and to clear stale Adam moments for
        # the standard-deviation parameter.
        actor_critic = getattr(algorithm, "actor_critic", None)
        if (
            actor_critic is not None
            and optimizer is not None
            and hasattr(actor_critic, "prepare_safe_resume")
            and actor_critic.prepare_safe_resume(optimizer)
        ):
            std_values = ", ".join(f"{value:.3f}" for value in actor_critic.std.detach().cpu().tolist())
            print(f"[INFO]: Applied safe-resume action std caps: [{std_values}]")

    # dump the configuration into log-directory
    if not ("LOCAL_RANK" in os.environ and dist.get_rank() > 0):
        # prevent dumping the config in non-rank-0 process
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    if args_cli.cprofile:
        import cProfile

        cprofile = cProfile.Profile()
        print(
            "Profiling enabled, a .profile file will be saved in the log directory after the program successfully"
            " finished."
        )
        cprofile.enable()

    # run training
    try:
        runner.learn(
            num_learning_iterations=agent_cfg.max_iterations,
            init_at_random_ep_len=getattr(agent_cfg, "init_at_random_ep_len", False),
        )
    except KeyboardInterrupt:
        # Keep a recoverable checkpoint when the user stops a run between
        # regular save intervals.  The iteration number denotes the last
        # completed update, which is the correct resume boundary.
        interrupted_iteration = int(getattr(runner, "current_learning_iteration", 0))
        interrupted_path = os.path.join(log_dir, f"model_{interrupted_iteration}_interrupt.pt")
        try:
            runner.save(interrupted_path)
            print(f"\n[INFO]: Training interrupted; checkpoint saved to: {interrupted_path}")
        except Exception as save_error:
            print(f"\n[WARNING]: Training interrupted and checkpoint saving failed: {save_error}")
    finally:
        if args_cli.cprofile:
            cprofile.disable()
            cprofile.dump_stats(os.path.join(log_dir, "cprofile_stats.profile"))

        if "LOCAL_RANK" in os.environ:
            dist.destroy_process_group()
        # close the simulator
        env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
