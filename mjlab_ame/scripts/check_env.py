"""Smoke test: build the AME mjlab G1 env, check observation dims and the encoder.

Usage:
    python mjlab_ame/scripts/check_env.py --num_envs 4 --steps 5
"""

from __future__ import annotations

import argparse

import torch
from tensordict import TensorDict

import mjlab_ame  # noqa: F401  (registers tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab_ame.models import AmeEncoderModel


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--task", default="AME-G1-29DOF-MJLab-v0")
  parser.add_argument("--num_envs", type=int, default=4)
  parser.add_argument("--steps", type=int, default=5)
  parser.add_argument("--device", default="cuda:0")
  args = parser.parse_args()

  cfg = load_env_cfg(args.task)
  cfg.scene.num_envs = args.num_envs
  cfg.episode_length_s = 20.0
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)

  obs, _ = env.reset()
  obs_td = TensorDict(obs, batch_size=[env.num_envs])
  print("[INFO] observation groups:", {k: tuple(v.shape) for k, v in obs.items()})
  actor_dim = obs["actor"].shape[-1]
  critic_dim = obs["critic"].shape[-1]
  print(f"[INFO] actor dim={actor_dim}, critic dim={critic_dim}, actions={env.action_manager.total_action_dim}")
  assert actor_dim == 2175, actor_dim
  assert critic_dim == 2178, critic_dim

  actor = AmeEncoderModel(
    obs_td, {"actor": ("actor",), "critic": ("critic",)}, "actor", env.action_manager.total_action_dim
  ).to(args.device)
  actor.eval()
  with torch.no_grad():
    out = actor(obs_td)
    encoded, attn = actor.encoder(torch.cat([obs_td[g] for g in actor.obs_groups], dim=-1))
  print(f"[INFO] actor output {tuple(out.shape)}, latent {tuple(encoded.shape)}, attn {tuple(attn.shape)}")
  assert attn.shape[-1] == 187, attn.shape
  print(f"[INFO] params: {sum(p.numel() for p in actor.parameters())/1e6:.3f} M")

  for i in range(args.steps):
    actions = torch.zeros(
      (env.num_envs, env.action_manager.total_action_dim), device=args.device
    )
    obs, rew, term, trunc, extras = env.step(actions)
    if i == 0 or i == args.steps - 1:
      robot = env.scene["robot"]
      base_z = robot.data.root_link_pos_w[:, 2].mean().item()
      z = obs["actor"][:, -2079:].reshape(env.num_envs, 21, 33, 3)[..., 2]
      print(
        f"[step {i}] reward={rew.mean().item():+.4f} base_z={base_z:.3f} "
        f"map_z=[{z.min().item():.3f}, {z.max().item():.3f}] "
        f"terminated={term.sum().item()} truncated={trunc.sum().item()}"
      )
  env.close()
  print("[OK] env + AME encoder smoke test passed")


if __name__ == "__main__":
  main()
