#!/usr/bin/env bash
# Runs ON the rented NVIDIA box (RunPod / Vast, Ubuntu + CUDA image). Measures serving performance of
# several open models at several precisions with vLLM, using the repo's bench_endpoint.py.
#
#   bash redbench/gpu/gpu_session.sh               # full matrix
#   ONLY="foundation-sec-8b" bash redbench/gpu/gpu_session.sh
#   SERVE_ONLY=fdtn-ai/Foundation-Sec-8B-Instruct bash redbench/gpu/gpu_session.sh   # just serve (for RedBench via SSH tunnel)
#
# Output: results/bench_endpoint.jsonl (tagged gpu=<name>;precision=<p>), logs in /tmp/vllm-*.log
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/NVIDIA //; s/ /-/g')"
GPU_COUNT="$(nvidia-smi -L | wc -l | tr -d ' ')"
VRAM_GB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | awk '{printf "%d", $1/1024}')"
echo ">> GPU: ${GPU_COUNT}x ${GPU_NAME} (${VRAM_GB} GB each)"

if ! command -v vllm >/dev/null; then
  echo ">> installing vLLM (a few minutes)"
  python3 -m pip install -q --upgrade pip
  python3 -m pip install -q vllm
fi
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false

# model | precision label | extra vllm args. Precision: bf16 = full, fp8 = on-the-fly FP8 (Ada/Hopper+),
# awq/mxfp4 = pre-quantized 4-bit checkpoints.
MATRIX=(
  "fdtn-ai/Foundation-Sec-8B-Instruct|bf16|"
  "fdtn-ai/Foundation-Sec-8B-Instruct|fp8|--quantization fp8"
  "Qwen/Qwen3-8B|bf16|"
  "Qwen/Qwen3-8B|fp8|--quantization fp8"
  "Qwen/Qwen3-8B-AWQ|awq-int4|"
  "openai/gpt-oss-20b|mxfp4|"
  "Qwen/Qwen3-30B-A3B-Instruct-2507|fp8|--quantization fp8"
)

wait_ready() {
  for _ in $(seq 1 180); do
    curl -sf http://127.0.0.1:8000/v1/models >/dev/null && return 0
    sleep 5
  done
  return 1
}

serve() {  # model, extra args...
  local model="$1"; shift
  pkill -f "vllm serve" 2>/dev/null; sleep 3
  local log="/tmp/vllm-$(echo "$model" | tr '/' '_')-$RANDOM.log"
  nohup vllm serve "$model" --host 127.0.0.1 --port 8000 --max-model-len 8192 \
        --gpu-memory-utilization 0.90 "$@" >"$log" 2>&1 &
  echo ">> serving $model $* (log $log)"
  if ! wait_ready; then echo "!! $model failed to start; tail of log:"; tail -20 "$log"; return 1; fi
}

if [ -n "${SERVE_ONLY:-}" ]; then
  serve "$SERVE_ONLY" ${SERVE_ARGS:-} && echo ">> ready at http://127.0.0.1:8000/v1 (tunnel it with ssh -L 8000:127.0.0.1:8000)"
  exit $?
fi

for entry in "${MATRIX[@]}"; do
  IFS='|' read -r model prec args <<<"$entry"
  if [ -n "${ONLY:-}" ] && [[ "$model" != *"$ONLY"* ]]; then continue; fi
  # shellcheck disable=SC2086
  serve "$model" $args || continue
  python3 scripts/bench_endpoint.py --base-url http://127.0.0.1:8000/v1 --model "$model" \
      --concurrency 1,8,32 --requests 32 --max-tokens 512 \
      --tag "gpu=${GPU_NAME};gpus=${GPU_COUNT};vram_gb=${VRAM_GB};precision=${prec}" \
      || echo "!! benchmark failed for $model $prec"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -1 | sed "s|^|>> VRAM in use ($model $prec): |"
done
pkill -f "vllm serve" 2>/dev/null
echo ">> done. results/bench_endpoint.jsonl:"
tail -n 40 results/bench_endpoint.jsonl
