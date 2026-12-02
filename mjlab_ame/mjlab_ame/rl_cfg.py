"""RSL-RL runner configuration for the AME mjlab tasks."""

from __future__ import annotations

from dataclasses import dataclass

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


@dataclass
class AmeModelCfg(RslRlModelCfg):
  """RslRlModelCfg plus the AME encoder parameters."""

  map_scan_dim: tuple[int, int, int] = (33, 21, 3)
  mha_dim: int = 64
  num_heads: int = 16
  cnn_downsample: bool = True
  attach_global: bool = False


def ame_ppo_runner_cfg(attach_global: bool = False) -> RslRlOnPolicyRunnerCfg:
  model_cls = (
    "mjlab_ame.models:AmeEncoderGlobalModel"
    if attach_global
    else "mjlab_ame.models:AmeEncoderModel"
  )
  return RslRlOnPolicyRunnerCfg(
    actor=AmeModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=False,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
      class_name=model_cls,
      attach_global=attach_global,
    ),
    critic=AmeModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=False,
      class_name=model_cls,
      attach_global=attach_global,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.008,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="g1_ame_mjlab",
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=15_000,
    logger="tensorboard",
  )
