#!/usr/bin/env bash
# Print progress / ETA of a running mjlab training job.
# Usage: bash mjlab_ame/scripts/watch_full_run.sh [log_file]
LOG=${1:-/tmp/mjlab_full3.log}
TOTAL=$(grep -oE "Learning iteration [0-9]+/[0-9]+" "$LOG" | tail -1 | cut -d' ' -f3 | cut -d/ -f2)
CUR=$(grep -oE "Learning iteration [0-9]+/[0-9]+" "$LOG" | tail -1 | cut -d'/' -f1 | tr -dc '0-9')
ELAPSED=$(grep -oE "Time elapsed: [0-9:]+" "$LOG" | tail -1 | cut -d' ' -f3)
if [ -z "$CUR" ]; then echo "no iteration found in $LOG"; exit 1; fi
# elapsed "H:MM:SS"
IFS=: read -r h m s <<< "$ELAPSED"
SEC=$((10#$h*3600 + 10#$m*60 + 10#$s))
PER=$(python3 -c "print(f'{$SEC/$CUR:.2f}')")
REMAIN=$(python3 -c "print(f'{($TOTAL-$CUR)*$SEC/$CUR/3600:.1f}')")
echo "log:      $LOG"
echo "progress: $CUR / $TOTAL  (elapsed $ELAPSED, $PER s/iter)"
echo "eta:      ${REMAIN} h remaining"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
