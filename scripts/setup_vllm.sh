#!/usr/bin/env bash
# vLLM gets its own venv because it pins a specific torch/CUDA version.
# Usage: ./scripts/setup_vllm.sh [vllm-version]     e.g. ./scripts/setup_vllm.sh 0.9.2
# Env:   PYTHON=python3.12  VENV_DIR=.venv-vllm
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$ROOT/.venv-vllm}"
PYTHON="${PYTHON:-python3}"
SPEC="vllm${1:+==$1}"

[ -d "$VENV_DIR" ] || "$PYTHON" -m venv "$VENV_DIR"
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip
# The default PyPI wheel targets a recent CUDA 12.x. For other CUDA versions see
# https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html
python -m pip install "$SPEC"
python -c "import vllm, torch; print(f'vllm {vllm.__version__} | torch {torch.__version__} cuda {torch.version.cuda} | gpu ok: {torch.cuda.is_available()}')"
echo "Done. Serve with: ./scripts/serve_vllm.sh <model>"
