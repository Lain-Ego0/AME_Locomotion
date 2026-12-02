"""Train an AME task on mjlab (thin wrapper that registers the tasks first).

Usage:
    python mjlab_ame/scripts/train.py AME-G1-29DOF-MJLab-v0 \
        --env.scene.num-envs 1024 --agent.max-iterations 1000
"""

import mjlab_ame  # noqa: F401  (registers AME tasks)

from mjlab.scripts.train import main

if __name__ == "__main__":
  main()
