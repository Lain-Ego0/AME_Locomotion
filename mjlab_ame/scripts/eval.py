"""Evaluate an AME policy in mjlab (velocity tracking, falls, attention).

Accepts either a native mjlab/RSL-RL 5 checkpoint (``actor_state_dict``) or an
Isaac Lab checkpoint converted with ``convert_isaac_lab_ckpt.py``.

Usage:
    python mjlab_ame/scripts/eval.py --checkpoint pretrained/mjlab_ame1.pt \
        --num_envs 64 --steps 1500 --out experiments/results/mjlab_eval_ame1
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from tensordict import TensorDict

import mjlab_ame  # noqa: F401  (registers tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab_ame.models import AmeEncoderGlobalModel, AmeEncoderModel

MAP_DIM = 33 * 21 * 3


def build_actor(task: str, obs: TensorDict, num_actions: int, device: str):
  rl_cfg = load_rl_cfg(task)
  a = rl_cfg.actor
  cls = AmeEncoderGlobalModel if getattr(a, "attach_global", False) else AmeEncoderModel
  model = cls(
    obs=obs,
    obs_groups={"actor": ("actor",), "critic": ("critic",)},
    obs_set="actor",
    output_dim=num_actions,
    hidden_dims=tuple(a.hidden_dims),
    activation=a.activation,
    obs_normalization=False,
    distribution_cfg={
      "class_name": "GaussianDistribution",
      "init_std": 1.0,
      "std_type": "scalar",
    },
    map_scan_dim=tuple(a.map_scan_dim),
    mha_dim=a.mha_dim,
    num_heads=a.num_heads,
    cnn_downsample=a.cnn_downsample,
    attach_global=getattr(a, "attach_global", False),
  ).to(device)
  model.eval()
  return model


def quat_to_roll_pitch(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  w, x, y, z = q.unbind(-1)
  roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
  pitch = torch.asin(torch.clamp(2 * (w * y - z * x), -1.0, 1.0))
  return roll, pitch


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--task", default="AME-G1-29DOF-MJLab-v0")
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument("--num_envs", type=int, default=64)
  parser.add_argument("--steps", type=int, default=1500)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--blind", action="store_true", help="Zero the elevation map (terrain-blind ablation).")
  parser.add_argument("--video", action="store_true")
  parser.add_argument("--video_length", type=int, default=300)
  parser.add_argument("--out", default="experiments/results/mjlab_eval")
  parser.add_argument("--label", default="ame_mjlab")
  parser.add_argument("--terrain_level", type=int, default=None, help="Fix the terrain curriculum level for evaluation.")
  parser.add_argument("--isaaclab_pose", action="store_true", help="Use the Isaac Lab G1 keyframe (pose parity for zero-shot transfer).")
  args = parser.parse_args()

  os.makedirs(args.out, exist_ok=True)
  if args.video:
    os.environ.setdefault("MUJOCO_GL", "egl")

  cfg = load_env_cfg(args.task, play=True)
  if args.isaaclab_pose:
    from mjlab_ame.env_cfg import apply_isaaclab_initial_pose

    apply_isaaclab_initial_pose(cfg)
  if args.terrain_level is not None and cfg.scene.terrain is not None:
    cfg.scene.terrain.max_init_terrain_level = args.terrain_level
  cfg.scene.num_envs = args.num_envs
  cfg.seed = args.seed
  render_mode = "rgb_array" if args.video else None
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode=render_mode)
  if args.video:
    from mjlab.utils.wrappers import VideoRecorder

    env = VideoRecorder(
      env,
      video_folder=os.path.join(args.out, "videos"),
      step_trigger=lambda step: step == 0,
      video_length=min(args.video_length, args.steps),
      name_prefix=args.label,
      disable_logger=True,
    )

  obs, _ = env.reset()
  obs_td = TensorDict(obs, batch_size=[env.num_envs])
  num_actions = env.action_manager.total_action_dim
  model = build_actor(args.task, obs_td, num_actions, args.device)

  ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
  actor_sd = ckpt.get("actor_state_dict", ckpt.get("model_state_dict"))
  model.load_state_dict(actor_sd, strict=True)
  print(f"[INFO] loaded {args.checkpoint} (iter={ckpt.get('iter')}) into AME actor")

  robot = env.scene["robot"]
  dt = env.step_dt
  n = env.num_envs
  term_counts = torch.zeros(n, device=args.device)
  first_fall = torch.full((n,), -1.0, device=args.device)
  ep_returns = torch.zeros(n, device=args.device)
  ep_lengths = torch.zeros(n, device=args.device)
  ep_done_returns, ep_done_lengths, ep_falls = [], [], []

  series = {k: [] for k in ("rew", "err_vx", "err_vy", "err_wz", "height", "roll", "pitch")}
  attn_sum = torch.zeros(187, device=args.device)
  attn_steps = 0
  entropies = []
  snapshots = []
  map_snapshots = []

  for t in range(args.steps):
    with torch.inference_mode():
      if args.blind:
        obs = {k: v.clone() for k, v in obs.items()}
        obs["actor"][:, -MAP_DIM:] = 0.0
      obs_td = TensorDict(obs, batch_size=[n])
      actions = model(obs_td)
      obs, rewards, terminated, truncated, _ = env.step(actions)

      cmd = env.command_manager.get_command("twist")
      vel_b = robot.data.root_link_lin_vel_b
      ang_b = robot.data.root_link_ang_vel_b
      err_vx = (cmd[:, 0] - vel_b[:, 0]).abs()
      err_vy = (cmd[:, 1] - vel_b[:, 1]).abs()
      err_wz = (cmd[:, 2] - ang_b[:, 2]).abs()
      roll, pitch = quat_to_roll_pitch(robot.data.root_link_quat_w)
      height = robot.data.root_link_pos_w[:, 2]

      attn = model.last_attention.mean(dim=1)  # (N, 187)
      attn_sum += attn.sum(dim=0)
      attn_steps += 1
      p = attn / (attn.sum(dim=-1, keepdim=True) + 1e-9)
      entropies.append(float(-(p * (p + 1e-9).log()).sum(dim=-1).mean()))

      if t % 10 == 0 or t == args.steps - 1:
        series["rew"].append(float(rewards.mean()))
        series["err_vx"].append(float(err_vx.mean()))
        series["err_vy"].append(float(err_vy.mean()))
        series["err_wz"].append(float(err_wz.mean()))
        series["height"].append(float(height.mean()))
        series["roll"].append(float(roll.abs().mean()))
        series["pitch"].append(float(pitch.abs().mean()))

      if t in (0, 150, args.steps - 1):
        z = obs["actor"][0, -MAP_DIM:].reshape(21, 33, 3)[..., 2]
        snapshots.append(dict(step=t, attn=attn[0].reshape(11, 17).cpu().numpy()))
        map_snapshots.append(dict(step=t, z=z.cpu().numpy()))

      term_counts += terminated.float()
      first_fall[(terminated) & (first_fall < 0)] = float(t)
      ep_returns += rewards
      ep_lengths += 1
      done = terminated | truncated
      if done.any():
        ids = done.nonzero(as_tuple=False).squeeze(-1)
        ep_done_returns.extend(ep_returns[ids].cpu().tolist())
        ep_done_lengths.extend(ep_lengths[ids].cpu().tolist())
        ep_falls.extend(terminated[ids].cpu().tolist())
        ep_returns[ids] = 0.0
        ep_lengths[ids] = 0.0

  series_np = {k: np.asarray(v) for k, v in series.items()}
  np.savez(os.path.join(args.out, "timeseries.npz"), **series_np)

  attn_mean = (attn_sum / max(attn_steps, 1)).reshape(11, 17).cpu().numpy()
  metrics = {
    "label": args.label,
    "checkpoint": args.checkpoint,
    "task": args.task,
    "simulator": "mjlab-1.6.0 (MuJoCo-Warp)",
    "num_envs": n,
    "steps": args.steps,
    "sim_seconds": args.steps * dt,
    "seed": args.seed,
    "blind": args.blind,
    "mean_reward_per_step": float(series_np["rew"].mean()),
    "mean_abs_err_vx": float(series_np["err_vx"].mean()),
    "mean_abs_err_vy": float(series_np["err_vy"].mean()),
    "mean_abs_err_wz": float(series_np["err_wz"].mean()),
    "tracking_rate_0p25": float(
      ((series_np["err_vx"] ** 2 + series_np["err_vy"] ** 2) < 0.25**2).mean()
    ),
    "mean_base_height": float(series_np["height"].mean()),
    "mean_abs_roll": float(series_np["roll"].mean()),
    "mean_abs_pitch": float(series_np["pitch"].mean()),
    "num_falls": int(term_counts.sum().item()),
    "falls_per_env_second": float(term_counts.sum().item() / (n * args.steps * dt)),
    "env_survival_rate": float((term_counts == 0).float().mean().item()),
    "mean_time_to_first_fall_s": float(first_fall[first_fall >= 0].mean().item() * dt)
    if (first_fall >= 0).any()
    else None,
    "num_episodes": len(ep_done_returns),
    "mean_episode_return": float(np.mean(ep_done_returns)) if ep_done_returns else None,
    "mean_episode_length_s": float(np.mean(ep_done_lengths) * dt) if ep_done_lengths else None,
    "attention_entropy_mean": float(np.mean(entropies)),
    "attention_mean_grid": attn_mean.tolist(),
  }
  with open(os.path.join(args.out, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)
  np.savez(
    os.path.join(args.out, "attention.npz"),
    mean_attn=attn_mean,
    entropy=np.asarray(entropies),
    **{f"snapshot_{i}_attn": s["attn"] for i, s in enumerate(snapshots)},
    **{f"snapshot_{i}_zmap": m["z"] for i, m in enumerate(map_snapshots)},
  )
  print(json.dumps({k: v for k, v in metrics.items() if k != "attention_mean_grid"}, indent=2))
  env.close()


if __name__ == "__main__":
  main()
