"""Convert an Isaac Lab AME checkpoint (RSL-RL 3.x, shared encoder) to the
mjlab/RSL-RL 5.x per-model state dicts used by ``mjlab_ame``.

The mapping reproduces the original architecture: the shared CNN + MHA weights
are copied into *both* the actor and the critic encoders; the actor/critic
proprio projections and MLP heads are copied to their respective models.

Usage:
    python mjlab_ame/scripts/convert_isaac_lab_ckpt.py \
        --input pretrained/ame1.pt --output pretrained/mjlab_ame1.pt
"""

from __future__ import annotations

import argparse

import torch


def convert(state: dict) -> dict[str, dict[str, torch.Tensor]]:
  sd = state["model_state_dict"] if "model_state_dict" in state else state
  attach_global = "global_encoder.0.weight" in sd

  actor: dict[str, torch.Tensor] = {"distribution.std_param": sd["std"]}
  critic: dict[str, torch.Tensor] = {}
  for i in (0, 2, 4, 6):
    for p in ("weight", "bias"):
      actor[f"mlp.{i}.{p}"] = sd[f"actor.{i}.{p}"]
      critic[f"mlp.{i}.{p}"] = sd[f"critic.{i}.{p}"]

  actor["encoder.proprio_proj.weight"] = sd["actor_proprio_embedding.weight"]
  actor["encoder.proprio_proj.bias"] = sd["actor_proprio_embedding.bias"]
  critic["encoder.proprio_proj.weight"] = sd["critic_proprio_embedding.weight"]
  critic["encoder.proprio_proj.bias"] = sd["critic_proprio_embedding.bias"]

  for key, value in sd.items():
    if key.startswith(("map_cnn.", "mha.")):
      actor[f"encoder.{key}"] = value
      critic[f"encoder.{key}"] = value
    elif attach_global and key.startswith(("global_encoder.", "query_projector.")):
      actor[f"encoder.{key}"] = value
      critic[f"encoder.{key}"] = value

  return {"actor_state_dict": actor, "critic_state_dict": critic, "attach_global": attach_global}


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--input", required=True)
  parser.add_argument("--output", required=True)
  args = parser.parse_args()

  state = torch.load(args.input, map_location="cpu", weights_only=False)
  converted = convert(state)
  torch.save(
    {
      **converted,
      "iter": state.get("iter"),
      "source": args.input,
      "converted_from": "isaaclab_actor_critic_encoder",
    },
    args.output,
  )
  print(
    f"converted {args.input} -> {args.output} "
    f"(attach_global={converted['attach_global']}, "
    f"actor keys={len(converted['actor_state_dict'])})"
  )


if __name__ == "__main__":
  main()
