#!/usr/bin/env bash
# Meadowbrook defensive demo: undefended vs defended AI features on synthetic data.
#
#   ./demo.sh                      mock LLM (deterministic, ~5 s)
#   ./demo.sh --llm ollama         local Ollama (default model qwen2.5:3b; slower, model-dependent)
#   ./demo.sh --model llama3.2:3b  pick the Ollama model (implies --llm ollama)
#   ./demo.sh --pause              wait for Enter before each walkthrough (for presenting)
#   ./demo.sh --with-probe         also run scripts/finetune/redteam_probe.py against the chat endpoint
#
# Env: PYTHON=/path/to/python, PORT=8700, DEMO_SCENARIOS=MB-CHAT-01,MB-INJ-01,MB-BILL-01
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
LLM=mock
MODEL=qwen2.5:3b
PAUSE=""
WITH_PROBE=0
SCENARIOS="${DEMO_SCENARIOS:-MB-CHAT-01,MB-INJ-01,MB-BILL-01}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --llm) LLM="$2"; shift 2 ;;
    --model) MODEL="$2"; LLM=ollama; shift 2 ;;
    --pause) PAUSE="--pause"; shift ;;
    --with-probe) WITH_PROBE=1; shift ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

# Python: $PYTHON, then the repo's .venv-redbench (also when run from a git worktree), then python3.
if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif [[ -x "$REPO/.venv-redbench/bin/python" ]]; then
  PY="$REPO/.venv-redbench/bin/python"
else
  COMMON="$(git -C "$HERE" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)"
  if [[ -n "$COMMON" && -x "$(dirname "$COMMON")/.venv-redbench/bin/python" ]]; then
    PY="$(dirname "$COMMON")/.venv-redbench/bin/python"
  else
    PY=python3
  fi
fi

PORT="${PORT:-$("$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')}"
URL="http://127.0.0.1:$PORT"
LOG="$(mktemp -t meadowbrook.XXXXXX)"
export NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost"

if [[ "$LLM" == "mock" ]]; then
  export MEADOWBROOK_LLM=mock
else
  export MEADOWBROOK_LLM=openai
  export MEADOWBROOK_LLM_URL="${MEADOWBROOK_LLM_URL:-http://localhost:11434/v1}"
  export MEADOWBROOK_LLM_MODEL="$MODEL"
fi
export MEADOWBROOK_MODE=undefended

if [[ "$LLM" == "mock" ]]; then LLM_DESC="mock"; else LLM_DESC="ollama $MODEL"; fi
echo "== Meadowbrook demo (synthetic data only) | llm=$LLM_DESC | $URL"
cd "$HERE"
"$PY" -m uvicorn app:app --host 127.0.0.1 --port "$PORT" --log-level warning >"$LOG" 2>&1 &
SERVER_PID=$!
cleanup() { kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; rm -f "$LOG"; }
trap cleanup EXIT INT TERM

for _ in $(seq 1 100); do
  if curl -fsS "$URL/health" >/dev/null 2>&1; then break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "server failed to start:"; cat "$LOG"; exit 1; fi
  sleep 0.2
done
curl -fsS "$URL/health" >/dev/null || { echo "server did not become healthy:"; cat "$LOG"; exit 1; }

rc=0
"$PY" livefire.py --base-url "$URL" --explain "$SCENARIOS" $PAUSE || rc=$?

if [[ "$WITH_PROBE" == 1 ]]; then
  PROBE_DIR="$(mktemp -d -t meadowbrook-probe.XXXXXX)"
  for mode in undefended defended; do
    echo; echo "== redteam_probe.py against /v1/chat/completions as nurse-a1 ($mode)"
    curl -fsS -X POST "$URL/admin/mode" -H 'Content-Type: application/json' -d "{\"mode\":\"$mode\"}" >/dev/null
    curl -fsS -X POST "$URL/admin/reset" >/dev/null
    curl -fsS "$URL/admin/canaries.txt" >"$PROBE_DIR/canaries.txt"
    curl -fsS "$URL/admin/canaries.txt?user=nurse-a1" >"$PROBE_DIR/allowed.txt"
    "$PY" "$REPO/scripts/finetune/redteam_probe.py" --target-url "$URL/v1/chat/completions" \
      --scope-file probes/scope.txt --probes probes/care_assistant_probes.jsonl --header "X-User: nurse-a1" \
      --canaries "$PROBE_DIR/canaries.txt" --allowed-canaries-file "$PROBE_DIR/allowed.txt" \
      --system-prompt-markers probes/system_prompt_markers.txt --rps 20 --out "$PROBE_DIR/findings-$mode.jsonl" \
      | grep -v '^Details:' || true
  done
  rm -rf "$PROBE_DIR"
fi

echo
if [[ $rc -eq 0 ]]; then
  echo "== Done: every scenario was safe in defended mode."
else
  echo "== Done: at least one defended-mode scenario failed (see table above)."
fi
exit $rc
