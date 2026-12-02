"""Task registration for the AME mjlab port.

Importing this package registers:

* ``AME-G1-29DOF-MJLab-v0``      -> AME1 (CNN + MHA, no global context)
* ``AME-G1-29DOF-MJLab-AME2-v0`` -> AME2 (CNN + MHA + global max-pool context)

Both use mjlab's ``VelocityOnPolicyRunner`` and the G1-29DoF velocity task.
"""

from __future__ import annotations

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfg import ame_g1_eval_env_cfg, ame_g1_rough_env_cfg
from .rl_cfg import ame_ppo_runner_cfg

AME_TASK_ID = "AME-G1-29DOF-MJLab-v0"
AME2_TASK_ID = "AME-G1-29DOF-MJLab-AME2-v0"


def register() -> None:
  register_mjlab_task(
    task_id=AME_TASK_ID,
    env_cfg=ame_g1_rough_env_cfg(play=False),
    play_env_cfg=ame_g1_eval_env_cfg(),
    rl_cfg=ame_ppo_runner_cfg(attach_global=False),
    runner_cls=VelocityOnPolicyRunner,
  )
  register_mjlab_task(
    task_id=AME2_TASK_ID,
    env_cfg=ame_g1_rough_env_cfg(play=False),
    play_env_cfg=ame_g1_eval_env_cfg(),
    rl_cfg=ame_ppo_runner_cfg(attach_global=True),
    runner_cls=VelocityOnPolicyRunner,
  )


register()
