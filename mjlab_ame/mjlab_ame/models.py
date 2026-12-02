"""AME terrain encoder for mjlab, ported to the RSL-RL 5.x model API.

The original implementation lives in ``rsl_rl/rsl_rl/modules/actor_critic_encoder.py``
of this repository (RSL-RL 3.0.1, shared encoder + two heads).  RSL-RL 5.x
separates the actor and the critic into independent *models*, so this port keeps
the encoder architecture identical but instantiates one encoder per model
(actor and critic no longer share CNN/MHA weights).  The attention semantics,
observation layout and head structure are unchanged.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP

MAP_SCAN_DIM = (33, 21, 3)  # (L=33 along x, W=21 along y, 3 xyz)


class AmeTerrainEncoder(nn.Module):
  """CNN + multi-head attention terrain encoder."""

  def __init__(
    self,
    proprio_dim: int,
    map_scan_dim: tuple[int, int, int] = MAP_SCAN_DIM,
    mha_dim: int = 64,
    num_heads: int = 16,
    cnn_downsample: bool = True,
    attach_global: bool = False,
  ) -> None:
    super().__init__()
    self.L, self.W, self.coord_dim = map_scan_dim
    self.mha_dim = mha_dim
    self.num_heads = num_heads
    self.cnn_downsample = cnn_downsample
    self.attach_global = attach_global
    self.cnn_output_dim = mha_dim

    if not cnn_downsample:
      self.map_cnn = nn.Sequential(
        nn.Conv2d(self.coord_dim, 16, kernel_size=5, padding=2),
        nn.ReLU(),
        nn.BatchNorm2d(16),
        nn.Conv2d(16, self.cnn_output_dim, kernel_size=5, padding=2),
        nn.ReLU(),
        nn.BatchNorm2d(self.cnn_output_dim),
      )
    else:
      self.map_cnn = nn.Sequential(
        nn.Conv2d(self.coord_dim, 16, kernel_size=5, padding=2, stride=2),
        nn.ReLU(),
        nn.BatchNorm2d(16),
        nn.Conv2d(16, self.cnn_output_dim, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.BatchNorm2d(self.cnn_output_dim),
      )

    self.proprio_proj = nn.Linear(proprio_dim, mha_dim)
    if attach_global:
      self.global_encoder = MLP(mha_dim, mha_dim, [256, 128], "elu")
      self.query_projector = nn.Linear(mha_dim * 2, mha_dim)
    else:
      self.global_encoder = None
      self.query_projector = None
    self.mha = nn.MultiheadAttention(mha_dim, num_heads, batch_first=True)

  @property
  def map_dim(self) -> int:
    return self.L * self.W * self.coord_dim

  @property
  def num_tokens(self) -> int:
    if self.cnn_downsample:
      return (self.L // 2 + 1) * (self.W // 2 + 1)
    return self.L * self.W

  @property
  def output_dim(self) -> int:
    return self.mha_dim * (2 if self.attach_global else 1) + self.proprio_proj.in_features

  def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    map_scan = obs[:, -self.map_dim :].reshape(-1, self.W, self.L, self.coord_dim)
    feats = self.map_cnn(map_scan.permute(0, 3, 1, 2))
    tokens = feats.permute(0, 2, 3, 1).reshape(-1, self.num_tokens, self.cnn_output_dim)

    proprio = obs[:, : -self.map_dim]
    proprio_emb = self.proprio_proj(proprio)

    if self.attach_global:
      assert self.global_encoder is not None and self.query_projector is not None
      global_feat = self.global_encoder(tokens).max(dim=1).values
      proprio_emb = self.query_projector(torch.cat([global_feat, proprio_emb], dim=-1))

    mha_out, attn = self.mha(proprio_emb.unsqueeze(1), tokens, tokens)
    mha_out = mha_out.squeeze(1)
    encoded = torch.cat([mha_out, proprio], dim=-1)
    if self.attach_global:
      encoded = torch.cat([global_feat, encoded], dim=-1)
    return encoded, attn


class AmeEncoderModel(MLPModel):
  """RSL-RL 5.x model whose latent is produced by the AME terrain encoder.

  The MLP head (``self.mlp``) keeps the RSL-RL distribution/export machinery;
  only ``get_latent`` is replaced by the CNN + MHA encoding.
  """

  def __init__(
    self,
    obs,
    obs_groups,
    obs_set: str,
    output_dim: int,
    hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
    activation: str = "elu",
    obs_normalization: bool = False,
    distribution_cfg: dict | None = None,
    map_scan_dim: tuple[int, int, int] = MAP_SCAN_DIM,
    mha_dim: int = 64,
    num_heads: int = 16,
    cnn_downsample: bool = True,
    attach_global: bool = False,
    **kwargs,
  ) -> None:
    if kwargs:
      print(f"[AME] ignoring unknown model kwargs: {sorted(kwargs)}")
    # Attributes needed by _get_latent_dim() during super().__init__().
    self.map_scan_dim = tuple(map_scan_dim)
    self._map_dim = int(self.map_scan_dim[0] * self.map_scan_dim[1] * self.map_scan_dim[2])
    self.mha_dim = mha_dim
    self.num_heads = num_heads
    self.cnn_downsample = cnn_downsample
    self.attach_global = attach_global
    self.last_attention: torch.Tensor | None = None

    super().__init__(
      obs=obs,
      obs_groups=obs_groups,
      obs_set=obs_set,
      output_dim=output_dim,
      hidden_dims=hidden_dims,
      activation=activation,
      obs_normalization=obs_normalization,
      distribution_cfg=distribution_cfg,
    )

    proprio_dim = self.obs_dim - self._map_dim
    if proprio_dim <= 0:
      raise ValueError(
        f"AME expects an elevation map of {self._map_dim} dims inside a {self.obs_dim}-dim "
        f"observation, got proprio_dim={proprio_dim}"
      )
    self.encoder = AmeTerrainEncoder(
      proprio_dim=proprio_dim,
      map_scan_dim=self.map_scan_dim,
      mha_dim=mha_dim,
      num_heads=num_heads,
      cnn_downsample=cnn_downsample,
      attach_global=attach_global,
    )
    print(
      f"[AME] encoder: proprio={proprio_dim}, map={self.map_scan_dim}, "
      f"tokens={self.encoder.num_tokens}, latent={self.encoder.output_dim}, "
      f"attach_global={attach_global}"
    )

  def _get_latent_dim(self) -> int:
    proprio_dim = self.obs_dim - self._map_dim
    return self.mha_dim * (2 if self.attach_global else 1) + proprio_dim

  def get_latent(self, obs, masks=None, hidden_state=None):  # noqa: ARG002
    obs_cat = torch.cat([obs[group] for group in self.obs_groups], dim=-1)
    latent, attn = self.encoder(obs_cat)
    self.last_attention = attn.detach()
    return latent

  def as_onnx(self, verbose: bool = False):  # type: ignore[override]
    """ONNX export that runs the AME encoder (the default MLP export skips it)."""
    return _OnnxAmeModel(self, verbose)

  def update_normalization(self, obs) -> None:
    # The AME encoder consumes raw observations (the reference config disables
    # observation normalization); keep proprio-only normalization opt-in.
    if self.obs_normalization:
      super().update_normalization(obs)


class _OnnxAmeModel(torch.nn.Module):
  """Exportable AME actor (encoder + MLP head + deterministic output)."""

  is_recurrent = False

  def __init__(self, model: "AmeEncoderModel", verbose: bool = False) -> None:
    super().__init__()
    self.verbose = verbose
    self.encoder = copy.deepcopy(model.encoder)
    self.mlp = copy.deepcopy(model.mlp)
    self.deterministic_output = (
      model.distribution.as_deterministic_output_module()
      if model.distribution is not None
      else torch.nn.Identity()
    )
    self.input_size = model.obs_dim

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    latent, _ = self.encoder(x)
    return self.deterministic_output(self.mlp(latent))

  def get_dummy_inputs(self) -> tuple[torch.Tensor]:
    return (torch.zeros(1, self.input_size),)

  @property
  def input_names(self) -> list[str]:
    return ["obs"]

  @property
  def output_names(self) -> list[str]:
    return ["actions"]


class AmeEncoderGlobalModel(AmeEncoderModel):
  """AME2 variant (``attach_global=True``: MLP + max-pool global context)."""

  def __init__(self, *args, **kwargs) -> None:
    kwargs.setdefault("attach_global", True)
    super().__init__(*args, **kwargs)
