#!/usr/bin/env bash
# Create a virtualenv and install the right PyTorch CUDA build + project requirements.
#
# Usage:
#   ./scripts/setup_env.sh            # auto-detect CUDA tag from driver
#   ./scripts/setup_env.sh cu128      # force a tag (cu118, cu121, cu124, cu126, cu128, ... or cpu)
#
# Env overrides:
#   PYTHON=python3.11   interpreter used to create the venv
#   VENV_DIR=.venv      venv location
#   EXTRAS="quant serve" which requirements/*.txt to add on top of core ("" for none)
#   TORCH_VERSION=2.7.1 pin a torch version (default: latest for the tag)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$ROOT/.venv}"
PYTHON="${PYTHON:-python3}"
EXTRAS="${EXTRAS-quant serve}"
TAG="${1:-${TORCH_CUDA:-auto}}"

detect_tag() {
  if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
    echo cpu; return
  fi
  local ver major minor n
  ver=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9]*\.[0-9]*\).*/\1/p' | head -1)
  major=${ver%%.*}; minor=${ver#*.}
  n=$((major * 10 + minor))          # 12.8 -> 128
  # Newest tag the driver can run. Update this list as PyTorch publishes new tags
  # (see https://pytorch.org/get-started/locally/).
  if   (( n >= 128 )); then echo cu128
  elif (( n >= 126 )); then echo cu126
  elif (( n >= 124 )); then echo cu124
  elif (( n >= 121 )); then echo cu121
  elif (( n >= 118 )); then echo cu118
  else echo "unsupported:$ver"; fi
}

[ "$TAG" = "auto" ] && TAG="$(detect_tag)"
if [[ "$TAG" == unsupported* ]]; then
  echo "Driver CUDA version ${TAG#unsupported:} is too old for current PyTorch wheels. Upgrade the NVIDIA driver." >&2
  exit 1
fi
echo ">> PyTorch build: $TAG"
echo ">> venv:          $VENV_DIR"

"$PYTHON" -c 'import sys; v=sys.version_info; assert (3,9) <= v[:2], v; \
print(f">> python:        {sys.version.split()[0]}"); \
(v[:2] > (3,12)) and print("   note: newest Python versions may lack wheels for bitsandbytes/vLLM; 3.10-3.12 is safest")'

if [ ! -d "$VENV_DIR" ]; then
  "$PYTHON" -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip wheel setuptools

TORCH_SPEC="torch${TORCH_VERSION:+==$TORCH_VERSION}"
python -m pip install "$TORCH_SPEC" --index-url "https://download.pytorch.org/whl/$TAG"

REQS=(-r "$ROOT/requirements/core.txt")
for extra in $EXTRAS; do
  if [ "$extra" = "quant" ] && [ "$TAG" = "cpu" ]; then
    echo ">> skipping quant extras on CPU build"; continue
  fi
  REQS+=(-r "$ROOT/requirements/$extra.txt")
done
python -m pip install "${REQS[@]}"

echo
python "$ROOT/scripts/verify_gpu.py" --quick || true
echo
echo "Done. Activate with:  source ${VENV_DIR#$ROOT/}/bin/activate"
