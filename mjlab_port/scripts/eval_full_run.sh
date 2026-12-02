#!/usr/bin/env bash
# Evaluate the full-scale mjlab run once it finishes and regenerate its figures.
# Usage: bash mjlab_ame/scripts/eval_full_run.sh [run_dir]
set -euo pipefail
cd "$(dirname "$0")/../.."
RUN_DIR=${1:-$(ls -td logs/rsl_rl/g1_ame_mjlab/*full_2x1536* | head -1)}
CKPT="$RUN_DIR/model_40000.pt"
if [ ! -f "$CKPT" ]; then
  echo "checkpoint not found: $CKPT"
  echo "latest checkpoints:"; ls -t "$RUN_DIR"/model_*.pt 2>/dev/null | head -3
  exit 1
fi
OUT=experiments/results/mjlab_eval_full
echo "== evaluating $CKPT"
python mjlab_ame/scripts/eval.py --checkpoint "$CKPT" --num_envs 64 --steps 1500 --seed 42 \
    --out "$OUT" --label mjlab_ame1_full
echo "== training curve (merged runs)"
python mjlab_ame/scripts/plot_training.py \
    --log-dir logs/rsl_rl/g1_ame_mjlab/2026-12-02_02-03-10_mjlab_ame_1024x1200 \
    --log-dir logs/rsl_rl/g1_ame_mjlab/2026-12-02_10-17-38_mjlab_ame_cont2000 \
    --log-dir "$RUN_DIR" \
    --out experiments/results/mjlab_figures/training_curve_full.png \
    --title "mjlab AME full-scale training (2x1536 envs, 40000 iterations, 2.95G steps)"
echo "== attention figure"
python experiments/plot_results.py --eval-dir "$OUT" --out experiments/results/mjlab_figures
echo "done. metrics: $OUT/metrics.json"
