#!/usr/bin/env bash
# Create the virtual environment in .venv and install the dependencies.
# Usage (from the repository root):  bash scripts/setup_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python - <<'PY'
import torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
PY
echo "Done. Activate the environment with:  source .venv/bin/activate"
