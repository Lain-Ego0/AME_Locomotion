"""Sanity check that the AME-G1-29DOF task builds and steps inside Isaac Sim.

Prints observation / action spaces, checks that the concatenated policy and
critic observations match the dimensions the pretrained checkpoints expect, and
runs a few zero-action steps while inspecting the height scanner.

Usage:
    python experiments/validate_env.py --task AME-G1-29DOF-v0 --num_envs 16 --steps 30 --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Validate the AME G1-29DOF task.")
parser.add_argument("--task", type=str, default="AME-G1-29DOF-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=30)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

import ame_locomotion.tasks  # noqa: F401

EXPECTED_POLICY_DIM = 2175  # 96 proprio + 33*21*3 elevation map
EXPECTED_CRITIC_DIM = 2178  # 99 proprio (adds base_lin_vel) + elevation map


def main() -> None:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=env_cfg)
    obs, _ = env.reset()

    policy_dim = obs["policy"].shape[-1]
    critic_dim = obs["critic"].shape[-1]
    print(f"[INFO] policy obs dim = {policy_dim}, critic obs dim = {critic_dim}")
    print(f"[INFO] action dim = {env.action_space.shape[-1]}")
    print(f"[INFO] num_envs = {env.unwrapped.num_envs}, step_dt = {env.unwrapped.step_dt}")

    scanner = env.unwrapped.scene["height_scanner"]
    hits = scanner.data.ray_hits_w
    print(f"[INFO] height scanner rays/env = {hits.shape[1]}")

    actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
    total_reward = torch.zeros(env.unwrapped.num_envs, device=env.unwrapped.device)
    max_steps = args_cli.steps
    for i in range(max_steps):
        obs, reward, terminated, truncated, extras = env.step(actions)
        total_reward += reward
        if i == 0 or i == max_steps - 1:
            z = env.unwrapped.scene["robot"].data.root_pos_w[:, 2]
            hz = hits[..., 2]
            valid = hz.abs() < 100
            print(
                f"[step {i:03d}] reward={reward.mean().item():+.3f} "
                f"base_z={z.mean().item():.3f} "
                f"scan_z=[{hz[valid].min().item():.3f}, {hz[valid].max().item():.3f}] "
                f"invalid_rays={int((~valid).sum())}"
            )

    print(f"[INFO] mean episode reward after {max_steps} steps: {total_reward.mean().item():+.3f}")
    print(
        "[CHECK] policy dim matches ckpt: "
        f"{policy_dim == EXPECTED_POLICY_DIM} | critic dim matches ckpt: {critic_dim == EXPECTED_CRITIC_DIM}"
    )
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
