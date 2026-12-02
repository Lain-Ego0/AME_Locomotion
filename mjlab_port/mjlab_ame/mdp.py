"""AME observation terms for mjlab (elevation map as xyz in the yaw frame)."""

from __future__ import annotations

import torch

from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

MAP_SCAN_DIM = (33, 21, 3)
HEIGHT_CLIP = (-1.2, 0.0)


def elevation_map(
  env,
  sensor_name: str = "terrain_scan",
  clip: tuple[float, float] = HEIGHT_CLIP,
  miss_value: float | None = None,
) -> torch.Tensor:
  """Flattened xyz coordinates of terrain hits in the (yaw-aligned) sensor frame.

  Port of the Isaac Lab ``mdp.elevation_map`` term from this project: the 33x21
  raycast grid (5 cm resolution, 1.6 m x 1.0 m) yields 693 points whose
  coordinates relative to the scan frame are flattened row-major (y outer,
  x inner) into ``33 * 21 * 3 = 2079`` values, with z clipped to [-1.2, 0].

  Rays that miss the terrain are written as ``(x, y, clip_min)`` so that they
  read as deep holes instead of "terrain at foot height".
  """
  sensor = env.scene[sensor_name]
  data = sensor.data

  # Positions of every hit relative to the scan frame origin.
  rel = data.hit_pos_w - data.frame_pos_w[:, :1]  # [B, N, 3]
  quat = data.frame_quat_w[:, 0]  # [B, 4] (w, x, y, z)
  yaw = yaw_quat(quat)
  yaw = yaw.unsqueeze(1).expand(-1, rel.shape[1], -1)
  coords = quat_apply_inverse(yaw.reshape(-1, 4), rel.reshape(-1, 3)).reshape(rel.shape)

  clip_min, clip_max = clip
  z = coords[..., 2].clamp(clip_min, clip_max)

  miss = data.distances < 0
  if miss_value is not None:
    z = torch.where(miss, torch.full_like(z, miss_value), z)
  else:
    z = torch.where(miss, torch.full_like(z, clip_min), z)
  coords = torch.cat([coords[..., :2], z.unsqueeze(-1)], dim=-1)

  return torch.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0).reshape(rel.shape[0], -1)
