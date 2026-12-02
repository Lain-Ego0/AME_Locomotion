"""Plot mjlab AME training curves from a tensorboard run directory."""

from __future__ import annotations

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def series(acc, tag):
  if tag not in acc.Tags()["scalars"]:
    return np.array([]), np.array([])
  ev = acc.Scalars(tag)
  return np.array([e.step for e in ev]), np.array([e.value for e in ev])


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--log-dir", action="append", required=True, help="May be passed multiple times; runs are merged by iteration.")
  parser.add_argument("--out", default="experiments/results/mjlab_figures/training_curve.png")
  parser.add_argument("--title", default="mjlab AME training (1024 envs, 24 steps/iter)")
  args = parser.parse_args()

  from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

  panels = [
    ("Train/mean_reward", "Mean reward per iteration", "tab:green"),
    ("Train/mean_episode_length", "Mean episode length [steps]", "tab:blue"),
    ("Metrics/twist/error_vel_xy", "Velocity tracking error [m/s]", "tab:red"),
    ("Curriculum/terrain_levels/mean", "Mean terrain level", "tab:purple"),
  ]
  # Merge runs: later runs continue at the checkpoint's iteration.
  merged: dict[str, dict[int, float]] = {tag: {} for tag, _, _ in panels}
  for log_dir in args.log_dir:
    files = glob.glob(os.path.join(log_dir, "events.out.tfevents*"))
    if not files:
      raise SystemExit(f"no tensorboard events in {log_dir}")
    acc = EventAccumulator(os.path.dirname(files[0]))
    acc.Reload()
    for tag in merged:
      xs, ys = series(acc, tag)
      for x, y in zip(xs, ys):
        merged[tag][int(x)] = float(y)

  fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), constrained_layout=True)
  for ax, (tag, title, color) in zip(axes.ravel(), panels):
    pts = sorted(merged[tag].items())
    xs = np.array([p[0] for p in pts])
    ys = np.array([p[1] for p in pts])
    if len(xs) == 0:
      ax.set_visible(False)
      continue
    ax.plot(xs, ys, color=color, lw=1.2)
    if len(xs) > 20:
      k = max(1, len(xs) // 25)
      ax.plot(xs[k - 1 :], np.convolve(ys, np.ones(k) / k, "valid"), "k--", lw=1.0, label=f"MA(k={k})")
      ax.legend(fontsize=7)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("iteration")
    ax.grid(alpha=0.3)
  fig.suptitle(args.title, fontsize=12)
  os.makedirs(os.path.dirname(args.out), exist_ok=True)
  fig.savefig(args.out, dpi=160)
  plt.close(fig)
  print(f"saved {args.out}")

  rw = np.array([p[1] for p in sorted(merged["Train/mean_reward"].items())])
  print(f"iterations={len(rw)} reward first={rw[0]:.2f} last={rw[-1]:.2f} max={rw.max():.2f}")


if __name__ == "__main__":
  main()
