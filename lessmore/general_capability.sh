#!/usr/bin/env bash
# Serve one model with the same vLLM/Harmony path used for more_allocation evaluation, then run the small
# deterministic general-capability spot check in lessmore/general_capability_eval.py.
# Usage: bash lessmore/general_capability.sh --model <model> [--outdir DIR] [--port 8000]
set -euo pipefail

MODEL=""
OUT=""
PORT="${PORT:-8000}"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --outdir|--out) OUT="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    *) if [ -z "$MODEL" ]; then MODEL="$1"; shift; else echo "unknown argument: $1" >&2; exit 1; fi ;;
  esac
done
[ -n "$MODEL" ] || { echo "usage: bash lessmore/general_capability.sh --model <model> [--outdir DIR]" >&2; exit 1; }
if [ -z "$OUT" ]; then OUT="/tmp/general-capability/$(echo "$MODEL" | tr '/ ' '__')"; fi
PYTHON_BIN="${PYTHON_BIN:-$(command -v python 2>/dev/null || command -v python3 2>/dev/null || true)}"
[ -n "$PYTHON_BIN" ] || { echo "neither python nor python3 is on PATH" >&2; exit 1; }
mkdir -p "$OUT"

ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOL_PLUGIN="$ROOT/docker/vllm/plugins/gpt_oss_text_tool_parser.py"
REASONING_PLUGIN="$ROOT/docker/vllm/plugins/gpt_oss_reasoning_parser.py"
[ -f "$TOOL_PLUGIN" ] || TOOL_PLUGIN=/opt/gpt_oss_text_tool_parser.py
[ -f "$REASONING_PLUGIN" ] || REASONING_PLUGIN=/opt/gpt_oss_reasoning_parser.py

vllm serve "$MODEL" --served-model-name eval-model --port "$PORT" --dtype auto --max-model-len 8192 \
  --gpu-memory-utilization 0.85 --enable-auto-tool-choice \
  --tool-parser-plugin "$TOOL_PLUGIN" --tool-call-parser gpt_oss_text \
  --reasoning-parser-plugin "$REASONING_PLUGIN" --reasoning-parser openai_gptoss \
  --chat-template "$ROOT/jinja-templates/gpt-oss/gpt-oss-harmony.jinja" --enable-prefix-caching \
  > "$OUT/vllm.log" 2>&1 &
SERVER_PID=$!
cleanup() { kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; }
trap cleanup EXIT

echo "waiting for vLLM to serve $MODEL (log: $OUT/vllm.log)"
for _ in $(seq 1 360); do
  if curl -sf "http://localhost:$PORT/v1/models" > /dev/null 2>&1; then break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "vLLM exited early; see $OUT/vllm.log"; exit 1; fi
  sleep 5
done
curl -sf "http://localhost:$PORT/v1/models" > /dev/null || { echo "server never became ready"; exit 1; }

PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" -m lessmore.general_capability_eval --model eval-model --base_url "http://localhost:$PORT/v1" --out "$OUT"
