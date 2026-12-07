#!/usr/bin/env bash
# Launch vLLM's OpenAI-compatible server.
# Usage: ./scripts/serve_vllm.sh <model-id-or-path> [extra vllm args...]
# Env:   HOST=127.0.0.1 PORT=8000 MAX_MODEL_LEN=8192 GPU_MEM_UTIL=0.90 TP=1 DTYPE=auto API_KEY=
# Examples:
#   TP=2 ./scripts/serve_vllm.sh meta-llama/Llama-3.1-70B-Instruct --quantization fp8
#   ./scripts/serve_vllm.sh Qwen/Qwen2.5-7B-Instruct-AWQ
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${1:?usage: serve_vllm.sh <model> [extra args]}"; shift

if [ -z "${VIRTUAL_ENV:-}" ] && [ -f "$ROOT/.venv-vllm/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$ROOT/.venv-vllm/bin/activate"
fi
command -v vllm >/dev/null || { echo "vllm not found. Run ./scripts/setup_vllm.sh" >&2; exit 1; }

ARGS=(
  --host "${HOST:-127.0.0.1}"
  --port "${PORT:-8000}"
  --dtype "${DTYPE:-auto}"
  --max-model-len "${MAX_MODEL_LEN:-8192}"
  --gpu-memory-utilization "${GPU_MEM_UTIL:-0.90}"
  --tensor-parallel-size "${TP:-1}"
)
[ -n "${API_KEY:-}" ] && ARGS+=(--api-key "$API_KEY")

echo ">> vllm serve $MODEL ${ARGS[*]} $*"
exec vllm serve "$MODEL" "${ARGS[@]}" "$@"
