"""AME (attention-based map encoding) locomotion port to mjlab 1.6.0.

Importing this package registers the AME G1-29DoF velocity tasks
(``AME-G1-29DOF-MJLab-v0`` and ``AME-G1-29DOF-MJLab-AME2-v0``).
"""

from . import tasks as _tasks  # noqa: F401  (registers the tasks on import)

__all__ = ["models", "mdp", "env_cfg", "rl_cfg", "terrain", "tasks"]
