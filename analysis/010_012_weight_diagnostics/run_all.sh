#!/usr/bin/env bash
# Recompute phase 1 only. Relative to this diagnosis within the TR project.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
D="$(cd "$(dirname "$0")" && pwd)"
cd "$D/../.."
export MPLCONFIGDIR="$D/logs/mpl"
mkdir -p "$D"/{logs,figures,results,configs}
execute_diagnostic() {
    local script="$1" log="$2"
    shift 2
    printf '%s   %s\n' "$(date -Iseconds)" "$log"
    nice -n 15 .venv/bin/python -Bu "$D/scripts/$script.py" "$@" > "$D/logs/$log.log" 2>&1 || {
        tail -25 "$D/logs/$log.log" >&2
        return 1
    }
}
execute_diagnostic inventory inventory
execute_diagnostic tr_weights tr_weights
for batch in 010 012; do
    execute_diagnostic joint "joint_${batch}" --batch "$batch"
done
for part in tr_weights_report tr_weights_figures tr_weights_chapter joint_report joint_plots joint_chapter capacity wide selection synthesis report verify; do
    execute_diagnostic "$part" "$part"
done
printf '%s\n' "$D/DIAGNOSTIC_REPORT.md"
