#!/usr/bin/env bash
# Capability probe for GPT-OSS on more_allocation inside one Halo vLLM job.
# Writes only under the output directory, normally a mounted Hugging Face Jobs bucket.
set -euo pipefail

MODEL="${1:-unsloth/gpt-oss-20b-BF16}"
OUT="${2:-/outputs/sparse-probe/gpt-oss-20b}"
SEED="${SEED:-101}"
EPISODES="${EPISODES:-24}"
PORT="${PORT:-8000}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 2>/dev/null || command -v python 2>/dev/null || true)}"

if [ -z "$PYTHON_BIN" ]; then
  echo "neither python3 nor python is on PATH" >&2
  exit 1
fi
mkdir -p "$OUT"

echo "PROBE phase=model-start model=$MODEL seed=$SEED episodes=$EPISODES unix=$(date +%s)"
vllm serve "$MODEL" \
  --served-model-name eval-model \
  --port "$PORT" \
  --dtype auto \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85 \
  --enable-auto-tool-choice \
  --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py \
  --tool-call-parser gpt_oss_text \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py \
  --reasoning-parser openai_gptoss \
  --chat-template /repo/jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
  --enable-prefix-caching \
  > "$OUT/vllm.log" 2>&1 &
SERVER_PID=$!
cleanup() {
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

for _ in $(seq 1 360); do
  if curl -sf "http://localhost:$PORT/v1/models" > /dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "vLLM exited early; see $OUT/vllm.log" >&2
    tail -120 "$OUT/vllm.log" >&2 || true
    exit 1
  fi
  sleep 5
done
curl -sf "http://localhost:$PORT/v1/models" > /dev/null || { echo "server never became ready" >&2; exit 1; }
echo "PROBE phase=server-ready unix=$(date +%s)"

mkdir -p "$OUT/seed-$SEED"
"$PYTHON_BIN" evaluate.py \
  --model eval-model \
  --seed "$SEED" \
  --episodes "$EPISODES" \
  --base_url "http://localhost:$PORT/v1" \
  --out "$OUT/seed-$SEED" \
  > "$OUT/seed-$SEED/eval.log" 2>&1
cat "$OUT/seed-$SEED/eval.log"

"$PYTHON_BIN" - "$OUT" "$MODEL" "$SEED" <<'PYEOF'
import json
import sys
import time
from pathlib import Path

out = Path(sys.argv[1])
metrics = json.loads((out / f"seed-{sys.argv[3]}" / "metrics.json").read_text())
summary = {
    "model": sys.argv[2],
    "seed": int(sys.argv[3]),
    "completed_unix": int(time.time()),
    **{key: value for key, value in metrics.items() if key != "per_episode"},
}
(out / "probe_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
print("PROBE_SUMMARY " + json.dumps(summary, sort_keys=True, allow_nan=False))
PYEOF

echo "PROBE phase=complete unix=$(date +%s)"
