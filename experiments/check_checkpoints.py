"""Static (torch-only) compatibility check for the pretrained AME checkpoints.

Builds ActorCriticEncoder with the observation dimensions of the G1-29DOF task
(policy: 2175 = 96 proprio + 33*21*3 map, critic: 2178 = 99 proprio + map) and
loads both released checkpoints.  Also runs a forward pass on random data so we
can verify the attention tensor shape (the MHA sequence length) without Isaac Sim.

Usage:
    python experiments/check_checkpoints.py
"""

import torch

from rsl_rl.modules import ActorCriticEncoder

POLICY_DIM = 2175
CRITIC_DIM = 2178
NUM_ACTIONS = 29
MAP_DIM = (33, 21, 3)

CKPTS = {
    "ame1.pt": dict(attach_global=False),
    "ame2.pt": dict(attach_global=True),
}


def build(attach_global: bool) -> ActorCriticEncoder:
    obs = {"policy": torch.zeros(2, POLICY_DIM), "critic": torch.zeros(2, CRITIC_DIM)}
    return ActorCriticEncoder(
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


def main() -> None:
    for name, kwargs in CKPTS.items():
        net = build(**kwargs)
        ckpt = torch.load(f"pretrained/{name}", map_location="cpu", weights_only=False)
        net.load_state_dict(ckpt["model_state_dict"], strict=True)
        net.eval()
        with torch.no_grad():
            obs = {
                "policy": torch.randn(2, POLICY_DIM),
                "critic": torch.randn(2, CRITIC_DIM),
            }
            mu, attn = net.act_inference(obs)
            val = net.evaluate(obs)
        seq_len = attn.shape[-1]
        print(
            f"[OK] {name}: iter={ckpt.get('iter')} attach_global={kwargs['attach_global']} "
            f"actions={tuple(mu.shape)} value={tuple(val.shape)} "
            f"attention={tuple(attn.shape)} (seq_len={seq_len}, heads={net.num_heads}) "
            f"params={sum(p.numel() for p in net.parameters()) / 1e6:.2f}M"
        )


if __name__ == "__main__":
    main()
