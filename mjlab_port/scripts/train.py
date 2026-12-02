"""Train an AME task on mjlab (registers the tasks, also in multi-GPU workers).

Usage:
    python mjlab_ame/scripts/train.py AME-G1-29DOF-MJLab-v0 \
        --env.scene.num-envs 2048 --agent.max-iterations 1000
"""

import mjlab_ame  # noqa: F401  (registers AME tasks)
from mjlab_ame.train_entry import install as install_train_entry

install_train_entry()

from mjlab.scripts.train import main  # noqa: E402

if __name__ == "__main__":
  main()
