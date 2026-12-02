"""Terrain set for the AME port (approximates the Isaac Lab project terrains)."""

from __future__ import annotations

from mjlab.terrains import TerrainGeneratorCfg
from mjlab.terrains.config import (
  box_random_grid,
  hf_pyramid_slope,
  hf_pyramid_slope_inv,
  narrow_beams,
  pyramid_stairs,
  pyramid_stairs_inv,
  random_rough,
  stepping_stones,
)

# Mapping with respect to the Isaac Lab project's ROUGH_TERRAINS_CFG:
#   pyramid_stairs / pyramid_stairs_inv  -> BoxPyramidStairs / BoxInvertedPyramidStairs
#   boxes                                -> box_random_grid
#   random_rough                         -> random_rough
#   hf_pyramid_slope(_inv)               -> hf_pyramid_slope(_inv)
#   hf_gaps (concentric gaps)            -> narrow_beams (negative-obstacle proxy)
#   stakes (alternating columns)         -> stepping_stones + narrow_beams
AME_TERRAINS_CFG = TerrainGeneratorCfg(
  size=(8.0, 8.0),
  border_width=20.0,
  num_rows=10,
  num_cols=20,
  sub_terrains={
    "pyramid_stairs": pyramid_stairs(
      proportion=0.15, step_height_range=(0.05, 0.2), step_width=0.3, platform_width=3.0
    ),
    "pyramid_stairs_inv": pyramid_stairs_inv(
      proportion=0.15, step_height_range=(0.05, 0.2), step_width=0.3, platform_width=3.0
    ),
    "boxes": box_random_grid(proportion=0.1, grid_width=0.45, grid_height_range=(0.05, 0.2)),
    "random_rough": random_rough(proportion=0.15, noise_range=(0.02, 0.10), noise_step=0.02),
    "slope": hf_pyramid_slope(proportion=0.1, slope_range=(0.0, 0.4)),
    "slope_inv": hf_pyramid_slope_inv(proportion=0.1, slope_range=(0.0, 0.4)),
    "stepping_stones": stepping_stones(
      proportion=0.15,
      stone_size_range=(0.25, 0.5),
      stone_distance_range=(0.05, 0.25),
      stone_height=0.0,
      floor_depth=2.0,
    ),
    "narrow_beams": narrow_beams(proportion=0.1, beam_width_range=(0.2, 0.4), beam_height=0.0),
  },
  add_lights=True,
)
