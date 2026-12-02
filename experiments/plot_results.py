"""Generate report figures from the evaluation / training artifacts.

Figures produced in ``--out``:
  * attention_<label>.png   : mean attention map + terrain/attention snapshot
  * timeseries_<label>.png  : reward / tracking error / base height over time
  * training_curve.png      : reward & episode length vs. iteration (tensorboard)

Usage:
    python experiments/plot_results.py --eval-dir experiments/results/eval_ame1_rough \
        --eval-dir experiments/results/eval_ame2_rough \
        --train-log logs/rsl_rl/g1_ame/<run> --out experiments/results/figures
"""

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_attention(eval_dir: str, out: str, label: str) -> None:
    data = np.load(os.path.join(eval_dir, "attention.npz"))
    mean_attn = data["mean_attn"]  # (11, 17)
    snap_keys = sorted(k for k in data.files if k.endswith("_attn"))
    zmap_keys = sorted(k for k in data.files if k.endswith("_zmap"))

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    ax = axes[0, 0]
    im = ax.imshow(mean_attn, origin="lower", cmap="magma", aspect="auto")
    ax.set_title(f"Mean attention over terrain tokens ({label})")
    ax.set_xlabel("token column (x)")
    ax.set_ylabel("token row (y)")
    fig.colorbar(im, ax=ax, shrink=0.85)

    ax = axes[0, 1]
    ent = data["entropy"]
    ax.plot(ent, lw=0.8, color="tab:blue")
    ax.set_title(f"Attention entropy (mean={ent.mean():.2f})")
    ax.set_xlabel("step")
    ax.set_ylabel("entropy [nats]")
    ax.grid(alpha=0.3)

    # snapshot overlay: elevation map + bilinearly up-sampled attention
    if snap_keys and zmap_keys:
        idx = min(1, len(snap_keys) - 1)  # second snapshot is usually more informative
        attn = data[snap_keys[idx]]
        z = data[zmap_keys[idx]][0] if data[zmap_keys[idx]].ndim == 3 else data[zmap_keys[idx]]
        ax = axes[1, 0]
        im = ax.imshow(z, origin="lower", cmap="terrain", aspect="auto", vmin=-1.2, vmax=0.2)
        ax.set_title("Elevation map (33x21, clipped [-1.2, 0])")
        fig.colorbar(im, ax=ax, shrink=0.85)

        ax = axes[1, 1]
        attn_up = np.kron(attn, np.ones((2, 2)))[: z.shape[0], : z.shape[1]]
        ax.imshow(z, origin="lower", cmap="gray", aspect="auto", vmin=-1.2, vmax=0.2)
        im = ax.imshow(attn_up, origin="lower", cmap="magma", aspect="auto", alpha=0.6)
        ax.set_title("Attention overlay on elevation map")
        fig.colorbar(im, ax=ax, shrink=0.85)

    fig.suptitle(f"AME terrain attention - {label}", fontsize=13)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_timeseries(eval_dir: str, out: str, label: str) -> None:
    d = np.load(os.path.join(eval_dir, "timeseries.npz"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    axes[0].plot(d["rew"], color="tab:green", lw=0.9)
    axes[0].set_title("mean reward / step")
    axes[1].plot(d["err_vx"], label="|vx err|", lw=0.9)
    axes[1].plot(d["err_vy"], label="|vy err|", lw=0.9)
    axes[1].plot(d["err_wz"], label="|wz err|", lw=0.9)
    axes[1].legend(fontsize=8)
    axes[1].set_title("velocity tracking error")
    axes[2].plot(d["height"], color="tab:purple", lw=0.9)
    axes[2].set_title("base height [m]")
    for ax in axes:
        ax.set_xlabel("logged sample (every 10 steps)")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Rollout statistics - {label}", fontsize=12)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_training(log_dir: str, out: str) -> None:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    files = glob.glob(os.path.join(log_dir, "events.out.tfevents*"))
    if not files:
        print(f"[WARN] no tensorboard events in {log_dir}")
        return
    acc = EventAccumulator(os.path.dirname(files[0]))
    acc.Reload()
    tags = set(acc.Tags()["scalars"])

    def series(tag):
        if tag not in tags:
            return np.array([]), np.array([])
        ev = acc.Scalars(tag)
        return np.array([e.step for e in ev]), np.array([e.value for e in ev])

    panels = [
        ("Train/mean_reward", "Mean reward per iteration", "tab:green"),
        ("Train/mean_episode_length", "Mean episode length [steps]", "tab:blue"),
        ("Metrics/base_velocity/error_vel_xy", "Velocity tracking error [m/s]", "tab:red"),
        ("Curriculum/terrain_levels", "Mean terrain level", "tab:purple"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), constrained_layout=True)
    for ax, (tag, title, color) in zip(axes.ravel(), panels):
        xs, ys = series(tag)
        if len(xs) == 0:
            ax.set_visible(False)
            continue
        ax.plot(xs, ys, color=color, lw=1.2)
        if len(xs) > 20:
            k = max(1, len(xs) // 25)
            sm = np.convolve(ys, np.ones(k) / k, mode="valid")
            ax.plot(xs[k - 1 :], sm, color="black", lw=1.0, ls="--", label=f"moving avg (k={k})")
            ax.legend(fontsize=7)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("iteration")
        ax.grid(alpha=0.3)
    fig.suptitle("Scaled-down AME training (1024 envs, 24 steps/iter)", fontsize=12)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", action="append", default=[])
    parser.add_argument("--train-log", default=None)
    parser.add_argument("--out", default="experiments/results/figures")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    summary = []
    for d in args.eval_dir:
        with open(os.path.join(d, "metrics.json")) as f:
            m = json.load(f)
        label = m.get("label", os.path.basename(d))
        plot_attention(d, os.path.join(args.out, f"attention_{label}.png"), label)
        plot_timeseries(d, os.path.join(args.out, f"timeseries_{label}.png"), label)
        summary.append(m)

    if args.train_log:
        plot_training(args.train_log, os.path.join(args.out, "training_curve.png"))

    if summary:
        keys = [
            "label", "mean_reward_per_step", "mean_abs_err_vx", "mean_abs_err_vy", "mean_abs_err_wz",
            "tracking_rate_0p25", "num_falls", "falls_per_env_second", "env_survival_rate",
            "mean_base_height", "mean_abs_roll", "mean_abs_pitch", "mean_terrain_level",
            "attention_entropy_mean",
        ]
        print("\n" + " | ".join(keys))
        for m in summary:
            print(" | ".join(str(round(m[k], 4)) if isinstance(m.get(k), float) else str(m.get(k, "-")) for k in keys))


if __name__ == "__main__":
    main()
