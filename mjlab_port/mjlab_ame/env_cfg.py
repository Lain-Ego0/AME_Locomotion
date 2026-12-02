"""AME velocity task for Unitree G1-29DoF on mjlab 1.6.0.

Built on top of mjlab's G1 velocity task: the reward/command/termination
machinery is mjlab's; the observations are re-arranged to match the Isaac Lab
project (proprio + 33x21x3 elevation map, no base linear velocity for the
actor) and the action scale is set to the project's uniform 0.25.
"""

from __future__ import annotations

import math
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.sensor import GridPatternCfg
from mjlab.tasks.velocity import mdp as vmdp
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_rough_env_cfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from .mdp import elevation_map
from .terrain import AME_TERRAINS_CFG

from mjlab.entity import EntityCfg

MAP_SCAN_DIM = (33, 21, 3)
SCAN_SIZE = (1.6, 1.0)
SCAN_RESOLUTION = 0.05


# Isaac Lab G1-29DoF keyframe (source/.../assets/robots/unitree.py), used to make
# observations/actions of the pretrained Isaac Lab policies comparable.
ISAACLAB_G1_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.8),
  joint_pos={
    "left_hip_pitch_joint": -0.1,
    "right_hip_pitch_joint": -0.1,
    ".*_knee_joint": 0.3,
    ".*_ankle_pitch_joint": -0.2,
    ".*_shoulder_pitch_joint": 0.3,
    "left_shoulder_roll_joint": 0.25,
    "right_shoulder_roll_joint": -0.25,
    ".*_elbow_joint": 0.97,
    "left_wrist_roll_joint": 0.15,
    "right_wrist_roll_joint": -0.15,
  },
  joint_vel={".*": 0.0},
)


def apply_isaaclab_initial_pose(cfg: ManagerBasedRlEnvCfg) -> None:
  cfg.scene.entities["robot"].init_state = ISAACLAB_G1_INIT_STATE


def _obs_group(terms: dict[str, ObservationTermCfg]) -> ObservationGroupCfg:
  return ObservationGroupCfg(
    terms=terms,
    concatenate_terms=True,
    enable_corruption=False,  # stage-1 of the reference config disables noise
  )


def ame_actor_terms() -> dict[str, ObservationTermCfg]:
  """Proprio (96) + elevation map (2079) = 2175, same order as Isaac Lab."""
  return {
    "base_ang_vel": ObservationTermCfg(
      func=vmdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
      scale=0.2,
    ),
    "projected_gravity": ObservationTermCfg(func=vmdp.projected_gravity),
    "command": ObservationTermCfg(
      func=vmdp.generated_commands, params={"command_name": "twist"}
    ),
    "joint_pos": ObservationTermCfg(func=vmdp.joint_pos_rel),
    "joint_vel": ObservationTermCfg(func=vmdp.joint_vel_rel, scale=0.05),
    "actions": ObservationTermCfg(func=vmdp.last_action),
    "elevation_map": ObservationTermCfg(
      func=elevation_map, params={"sensor_name": "terrain_scan"}
    ),
  }


def ame_critic_terms() -> dict[str, ObservationTermCfg]:
  """Adds privileged base linear velocity (2178 dims)."""
  terms = {
    "base_lin_vel": ObservationTermCfg(
      func=vmdp.builtin_sensor, params={"sensor_name": "robot/imu_lin_vel"}
    )
  }
  terms.update(ame_actor_terms())
  return terms


def ame_g1_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_rough_env_cfg(play=play)

  # --- terrain: the project's rough terrain mix -----------------------------
  terrain = cfg.scene.terrain
  assert terrain is not None
  generator = replace(AME_TERRAINS_CFG)
  generator.curriculum = not play
  terrain.terrain_generator = generator
  terrain.max_init_terrain_level = 5

  # --- elevation-map raycast sensor: 33x21 at 5 cm on the torso frame -------
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      sensor.pattern = GridPatternCfg(size=SCAN_SIZE, resolution=SCAN_RESOLUTION)
      sensor.max_distance = 5.0
      sensor.frame.name = "torso_link"

  # --- observations ---------------------------------------------------------
  cfg.observations["actor"] = _obs_group(ame_actor_terms())
  cfg.observations["critic"] = _obs_group(ame_critic_terms())

  # --- actions: uniform 0.25 rad scale, as in the Isaac Lab project ---------
  cfg.actions["joint_pos"].scale = 0.25

  # --- commands: the project's stage-1 sampling ranges ----------------------
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.resampling_time_range = (10.0, 10.0)
  twist.rel_standing_envs = 0.0
  twist.rel_heading_envs = 1.0
  twist.rel_forward_envs = 0.0
  twist.heading_command = True
  twist.heading_control_stiffness = 0.5
  twist.ranges.lin_vel_x = (0.0, 1.5)
  twist.ranges.lin_vel_y = (0.0, 0.0)
  twist.ranges.ang_vel_z = (-1.0, 1.0)
  twist.ranges.heading = (-math.pi, math.pi)

  # mjlab's base task ships a ``command_vel`` curriculum that overwrites the
  # command ranges below with (-1, 1) at step 0.  The Isaac Lab project keeps a
  # fixed forward-only range, so drop that term (keep the terrain curriculum).
  cfg.curriculum.pop("command_vel", None)

  # --- events: stage-1 parity (no pushes / mass / com / encoder bias) ------
  for event_name in ("push_robot", "base_com", "encoder_bias"):
    cfg.events.pop(event_name, None)

  # Finite episodes for evaluation/play so falls can be measured.
  cfg.episode_length_s = 20.0
  return cfg


def ame_g1_eval_env_cfg() -> ManagerBasedRlEnvCfg:
  """Frozen-difficulty variant used for evaluation (no curriculum, no pushes)."""
  cfg = ame_g1_rough_env_cfg(play=True)
  cfg.episode_length_s = 20.0
  cfg.curriculum = {}
  # Headless evaluation/video: the native debug visualizer needs a window, so
  # disable all debug drawing (command arrows, ray hits, terrain wireframe).
  for term in cfg.commands.values():
    if hasattr(term, "debug_vis"):
      term.debug_vis = False
  for sensor in cfg.scene.sensors or ():
    if hasattr(sensor, "debug_vis"):
      sensor.debug_vis = False
  if cfg.scene.terrain is not None and hasattr(cfg.scene.terrain, "debug_vis"):
    cfg.scene.terrain.debug_vis = False
  if cfg.scene.terrain is not None:
    cfg.scene.terrain.max_init_terrain_level = 5
    if cfg.scene.terrain.terrain_generator is not None:
      cfg.scene.terrain.terrain_generator.curriculum = False
      cfg.scene.terrain.terrain_generator.num_rows = 10
      cfg.scene.terrain.terrain_generator.num_cols = 20
  return cfg
