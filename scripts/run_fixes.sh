#!/usr/bin/env bash
# Re-run only what the journal revision needs (see fix_results.py).
# Usage (from the repository root, inside tmux, with .venv active):
#   bash scripts/run_fixes.sh              # both stages
#   bash scripts/run_fixes.sh optimizer    # CPU-only stage
#   bash scripts/run_fixes.sh attack       # GPU stage
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE="${1:-all}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MPLBACKEND=Agg
mkdir -p logs
python fix_results.py --stage "$STAGE" 2>&1 | tee "logs/fixes_${STAGE}_$(date +%Y%m%d_%H%M).log"
