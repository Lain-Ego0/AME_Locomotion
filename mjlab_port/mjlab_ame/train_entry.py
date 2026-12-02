"""Entry points that keep AME task registration alive in multi-GPU workers.

Two problems are handled here:

1. mjlab's ``launch_training`` hands ``run_train`` to torchrunx, which executes
   it in fresh worker processes that never import ``mjlab_ame``.  Wrapping
   ``run_train`` in an importable function makes every worker register the tasks.
2. Running from the repository root makes the *project* directory
   ``./mjlab_ame/`` shadow the installed ``mjlab_ame`` package (namespace-package
   shadowing), so the wrapper forces the real package onto ``sys.path`` and drops
   the shadowing entry before importing.
"""

from __future__ import annotations

import os
import sys

import mjlab.scripts.train as _train


def _import_real_mjlab_ame():
  pkg_dir = os.path.dirname(os.path.abspath(__file__))  # .../mjlab_ame/mjlab_ame
  parent = os.path.dirname(pkg_dir)  # .../mjlab_ame
  if parent not in sys.path:
    sys.path.insert(0, parent)
  shadow = sys.modules.get("mjlab_ame")
  if shadow is not None and getattr(shadow, "__file__", None) is None:
    # Namespace-package stub created from the repository root: drop it.
    del sys.modules["mjlab_ame"]
  import mjlab_ame  # noqa: F401  (registers the AME tasks)

  return mjlab_ame


def run_train_with_registration(*args, **kwargs):
  _import_real_mjlab_ame()
  return _train.run_train(*args, **kwargs)


def install() -> None:
  """Patch mjlab's launcher so single- and multi-GPU runs both register tasks."""
  _train.run_train = run_train_with_registration
