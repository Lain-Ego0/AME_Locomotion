"""Evaluate a pretrained AME checkpoint in Isaac Lab and log locomotion metrics.

The script builds the AME actor-critic (CNN + MHA terrain encoder) directly from
the checkpoint, runs it in the G1-29DOF velocity-tracking task, and records:

* velocity-tracking error (linear x/y and yaw rate), base height / attitude,
* per-episode return, episode length and fall rate,
* attention statistics over the 17x11 downsampled terrain tokens,
* optionally an mp4 video and a terrain/attention heat-map.

Usage:
    python experiments/eval_policy.py --checkpoint pretrained/ame1.pt \
        --task AME-G1-29DOF-v0 --num_envs 64 --steps 1500 --out experiments/results/eval_ame1
Add ``--attach_global`` for ame2.pt.  Add ``--video`` to record an mp4.
"""

import argparse
import json
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Evaluate a pretrained AME policy.")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--attach_global", action="store_true", default=False)
parser.add_argument("--task", type=str, default="AME-G1-29DOF-v0")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=1500)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--video_length", type=int, default=300)
parser.add_argument("--out", type=str, default="experiments/results/eval")
parser.add_argument("--label", type=str, default="policy")
parser.add_argument("--blind", action="store_true", default=False, help="Zero the elevation-map part of the observation (terrain-blind ablation).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.video:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab.utils.math import euler_xyz_from_quat
from isaaclab_tasks.utils import parse_env_cfg

import ame_locomotion.tasks  # noqa: F401

from rsl_rl.modules import ActorCriticEncoder

POLICY_DIM = 2175
CRITIC_DIM = 2178
NUM_ACTIONS = 29
MAP_DIM = (33, 21, 3)
GRID_H, GRID_W = 21, 33  # elevation map rows (y) and cols (x)
TOK_H, TOK_W = 11, 17  # downsampled attention grid


def build_policy(attach_global: bool) -> ActorCriticEncoder:
    obs = {"policy": torch.zeros(2, POLICY_DIM), "critic": torch.zeros(2, CRITIC_DIM)}
    net = ActorCriticEncoder(
        obs=obs,
        obs_groups={"policy": ["policy"], "critic": ["critic"]},
        num_actions=NUM_ACTIONS,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        init_noise_std=1.0,
        map_scan_dim=MAP_DIM,
        mha_dim=64,
        num_heads=16,
        cnn_downsample=True,
        attach_global=attach_global,
    )
    ckpt = torch.load(args_cli.checkpoint, map_location="cpu", weights_only=False)
    net.load_state_dict(ckpt["model_state_dict"], strict=True)
    net.eval()
    return net


def main() -> None:
    os.makedirs(args_cli.out, exist_ok=True)
    device = torch.device(args_cli.device if args_cli.device else "cuda:0")

    env_cfg = parse_env_cfg(args_cli.task, device=str(device), num_envs=args_cli.num_envs)
    env_cfg.seed = args_cli.seed
    # third-person camera that follows the robot (used by the viewport renderer)
    env_cfg.viewer.origin_type = "asset_root"
    env_cfg.viewer.asset_name = "robot"
    env_cfg.viewer.eye = (3.2, 3.2, 2.2)
    env_cfg.viewer.lookat = (0.0, 0.0, 0.45)
    render_mode = "rgb_array" if args_cli.video else None
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=render_mode)

    if args_cli.video:
        video_dir = os.path.join(args_cli.out, "videos")
        os.makedirs(video_dir, exist_ok=True)
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=video_dir,
            step_trigger=lambda step: step == 0,
            video_length=min(args_cli.video_length, args_cli.steps),
            disable_logger=True,
            name_prefix=args_cli.label,
        )
        print(f"[INFO] Recording video to {video_dir}")

    policy = build_policy(args_cli.attach_global).to(device)
    if args_cli.blind:
        print("[INFO] Terrain-blind ablation: zeroing the elevation-map observation")
    print(f"[INFO] Loaded {args_cli.checkpoint} into ActorCriticEncoder (attach_global={args_cli.attach_global})")

    obs, _ = env.reset(seed=args_cli.seed)
    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]
    dt = unwrapped.step_dt
    n = unwrapped.num_envs

    ep_returns = torch.zeros(n, device=device)
    ep_lengths = torch.zeros(n, device=device)
    term_counts = torch.zeros(n, device=device)
    first_fall_step = torch.full((n,), -1.0, device=device)
    ep_done_returns, ep_done_lengths, ep_falls = [], [], []
    ep_terrain_levels = []

    series = {k: [] for k in ["rew", "err_vx", "err_vy", "err_wz", "height", "roll", "pitch", "track"]}
    attn_sum = torch.zeros(TOK_H * TOK_W, device=device)
    attn_steps = 0
    attn_entropy = []
    attn_snapshots = []
    height_snapshots = []

    for t in range(args_cli.steps):
        if args_cli.blind:
            obs = {k: v.clone() for k, v in obs.items()}
            for k in ("policy", "critic"):
                obs[k][:, -MAP_DIM[0] * MAP_DIM[1] * MAP_DIM[2]:] = 0.0
        with torch.inference_mode():
            actions, attn = policy.act_inference({"policy": obs["policy"], "critic": obs["critic"]})
            obs, rewards, terminated, truncated, extras = env.step(actions)

            cmd = unwrapped.command_manager.get_command("base_velocity")
            vel_b = robot.data.root_lin_vel_b
            ang_b = robot.data.root_ang_vel_b
            err_vx = torch.abs(cmd[:, 0] - vel_b[:, 0])
            err_vy = torch.abs(cmd[:, 1] - vel_b[:, 1])
            err_wz = torch.abs(cmd[:, 2] - ang_b[:, 2])
            roll, pitch, _ = euler_xyz_from_quat(robot.data.root_quat_w)
            height = robot.data.root_pos_w[:, 2]
            track = ((cmd[:, :2] - vel_b[:, :2]).norm(dim=-1) < 0.25).float()

            a = attn.mean(dim=1)  # (N, tokens) averaged over heads
            attn_sum += a.sum(dim=0)
            attn_steps += 1
            p = a / (a.sum(dim=-1, keepdim=True) + 1e-9)
            attn_entropy.append(float(-(p * (p + 1e-9).log()).sum(dim=-1).mean()))

            if t % 10 == 0 or t == args_cli.steps - 1:
                series["rew"].append(float(rewards.mean()))
                series["err_vx"].append(float(err_vx.mean()))
                series["err_vy"].append(float(err_vy.mean()))
                series["err_wz"].append(float(err_wz.mean()))
                series["height"].append(float(height.mean()))
                series["roll"].append(float(roll.abs().mean()))
                series["pitch"].append(float(pitch.abs().mean()))
                series["track"].append(float(track.mean()))

            # terrain / map / attention snapshot of env 0 (only a few, for plots)
            if t in (0, 50, 150, 300, args_cli.steps - 1):
                map_xyz = obs["policy"][0, -MAP_DIM[0] * MAP_DIM[1] * MAP_DIM[2]:].reshape(GRID_H, GRID_W, 3)
                height_snapshots.append(dict(step=t, z=map_xyz[..., 2].cpu().numpy()[None],
                                             xyz=map_xyz.cpu().numpy()))
                attn_snapshots.append(dict(step=t, attn=a[0].reshape(TOK_H, TOK_W).cpu().numpy(),
                                           height=height[0].item(), cmd=cmd[0].cpu().numpy(),
                                           vel=vel_b[0].cpu().numpy()))

            ep_returns += rewards
            ep_lengths += 1
            term_counts += terminated.float()
            first_fall_step[(terminated) & (first_fall_step < 0)] = float(t)
            done = terminated | truncated
            if done.any():
                ids = done.nonzero(as_tuple=False).squeeze(-1)
                ep_done_returns.extend(ep_returns[ids].cpu().tolist())
                ep_done_lengths.extend(ep_lengths[ids].cpu().tolist())
                ep_falls.extend(terminated[ids].cpu().tolist())
                levels = unwrapped.scene.terrain.terrain_levels
                ep_terrain_levels.extend(levels[ids].cpu().tolist())
                ep_returns[ids] = 0.0
                ep_lengths[ids] = 0.0

    series = {k: np.asarray(v) for k, v in series.items()}
    np.savez(os.path.join(args_cli.out, "timeseries.npz"), **series)

    attn_mean = (attn_sum / max(attn_steps, 1)).reshape(TOK_H, TOK_W).cpu().numpy()
    metrics = {
        "label": args_cli.label,
        "checkpoint": args_cli.checkpoint,
        "attach_global": args_cli.attach_global,
        "task": args_cli.task,
        "num_envs": n,
        "steps": args_cli.steps,
        "sim_seconds": args_cli.steps * dt,
        "seed": args_cli.seed,
        "mean_reward_per_step": float(series["rew"].mean()),
        "mean_abs_err_vx": float(series["err_vx"].mean()),
        "mean_abs_err_vy": float(series["err_vy"].mean()),
        "mean_abs_err_wz": float(series["err_wz"].mean()),
        "tracking_rate_0p25": float(series["track"].mean()),
        "mean_base_height": float(series["height"].mean()),
        "mean_abs_roll": float(series["roll"].mean()),
        "mean_abs_pitch": float(series["pitch"].mean()),
        "num_episodes": len(ep_done_returns),
        "mean_episode_return": float(np.mean(ep_done_returns)) if ep_done_returns else None,
        "mean_episode_length_s": float(np.mean(ep_done_lengths) * dt) if ep_done_lengths else None,
        "num_falls": int(term_counts.sum().item()),
        "fall_rate": float(np.mean(ep_falls)) if ep_falls else 0.0,
        "falls_per_env_second": float(term_counts.sum().item() / (n * args_cli.steps * dt)),
        "env_survival_rate": float((term_counts == 0).float().mean().item()),
        "mean_time_to_first_fall_s": float(first_fall_step[first_fall_step >= 0].mean().item() * dt)
        if (first_fall_step >= 0).any()
        else None,
        "mean_terrain_level": float(np.mean(ep_terrain_levels)) if ep_terrain_levels else None,
        "attention_entropy_mean": float(np.mean(attn_entropy)),
        "attention_grid_shape": [TOK_H, TOK_W],
        "attention_mean_grid": attn_mean.tolist(),
    }
    with open(os.path.join(args_cli.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    np.savez(
        os.path.join(args_cli.out, "attention.npz"),
        mean_attn=attn_mean,
        entropy=np.asarray(attn_entropy),
        **{f"snapshot_{i}_attn": s["attn"] for i, s in enumerate(attn_snapshots)},
        **{f"snapshot_{i}_zmap": h["z"] for i, h in enumerate(height_snapshots)},
    )
    print(json.dumps({k: v for k, v in metrics.items() if k != "attention_mean_grid"}, indent=2))
    print(f"[INFO] Results saved to {args_cli.out}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
