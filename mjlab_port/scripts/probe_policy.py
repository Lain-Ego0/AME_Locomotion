"""Probe a trained policy: compare commanded vs achieved base velocity.

Usage:
    python mjlab_ame/scripts/probe_policy.py --checkpoint <ckpt> [--steps 300] [--terrain_level 0]
"""

from __future__ import annotations

import argparse

import torch
from tensordict import TensorDict

import mjlab_ame  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab_ame.models import AmeEncoderGlobalModel, AmeEncoderModel


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--num_envs", type=int, default=8)
  ap.add_argument("--steps", type=int, default=300)
  ap.add_argument("--terrain_level", type=int, default=0)
  ap.add_argument("--device", default="cuda:1")
  args = ap.parse_args()

  cfg = load_env_cfg("AME-G1-29DOF-MJLab-v0", play=True)
  if cfg.scene.terrain is not None:
    cfg.scene.terrain.max_init_terrain_level = args.terrain_level
  cfg.scene.num_envs = args.num_envs
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  obs, _ = env.reset()
  obs_td = TensorDict(obs, batch_size=[env.num_envs])

  a = load_rl_cfg("AME-G1-29DOF-MJLab-v0").actor
  cls = AmeEncoderGlobalModel if getattr(a, "attach_global", False) else AmeEncoderModel
  model = cls(
    obs_td, {"actor": ("actor",), "critic": ("critic",)}, "actor",
    env.action_manager.total_action_dim, hidden_dims=tuple(a.hidden_dims), activation=a.activation,
    obs_normalization=False,
    distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
    map_scan_dim=tuple(a.map_scan_dim), mha_dim=a.mha_dim, num_heads=a.num_heads,
    cnn_downsample=a.cnn_downsample, attach_global=getattr(a, "attach_global", False),
  ).to(args.device)
  model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"], strict=True)
  model.eval()

  robot = env.scene["robot"]
  rows = []
  for _ in range(args.steps):
    with torch.inference_mode():
      obs_td = TensorDict(obs, batch_size=[env.num_envs])
      actions = model(obs_td)
      obs, rew, term, trunc, _ = env.step(actions)
      cmd = env.command_manager.get_command("twist")
      v = robot.data.root_link_lin_vel_b
      w = robot.data.root_link_ang_vel_b
      rows.append(torch.cat([cmd[:, :3], v[:, :2], w[:, 2:3]], dim=-1).cpu())
  x = torch.stack(rows)  # (T, N, 6)
  m = x.mean(dim=(0, 1))
  print(f"checkpoint: {args.checkpoint}")
  print(f"mean over {args.steps} steps x {args.num_envs} envs, terrain level {args.terrain_level}:")
  print(f"  cmd   vx={m[0]:+.3f} vy={m[1]:+.3f} wz={m[2]:+.3f}")
  print(f"  actual vx={m[3]:+.3f} vy={m[4]:+.3f} wz={m[5]:+.3f}")
  print(f"  |vx| mean = {x[..., 3].abs().mean():.3f} m/s")


if __name__ == "__main__":
  main()
