#!/usr/bin/env bash
# Full pipeline (all tables, figures and attack studies of the paper).
# Reuses the published accuracy tables, so it skips the ~4.5 h profiling.
# Set PROFILE_FROM_SCRATCH=1 to recompute them instead.
# Usage (from the repository root, inside tmux, with .venv active):  bash scripts/run_full.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MPLBACKEND=Agg
export PA_BSI_RESULTS="results/run_$(date +%Y%m%d_%H%M)"
mkdir -p "$PA_BSI_RESULTS" logs
if [ "${PROFILE_FROM_SCRATCH:-0}" != "1" ]; then
  cp results/v18/accuracy_profile.csv results/v18/accuracy_profile_priv.csv \
     results/v18/cache_meta_2d.json results/v18/cache_meta_3d.json "$PA_BSI_RESULTS"/
fi
python pa_bsi.py 2>&1 | tee "logs/full_$(date +%Y%m%d_%H%M).log"
