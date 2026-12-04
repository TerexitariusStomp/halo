#!/usr/bin/env bash
# Score one model on the official more_allocation evaluation: serve it with vLLM on one GPU, then run
# evaluate.py on seeds 101/102/103, 24 episodes each (72 episodes total), exactly the protocol behind the
# numbers in competition/submission.yaml. Needs no token (all models public), uploads nothing, and writes
# only to the output directory (default /tmp, outside the repository tree).
#
# Usage:  bash lessmore/score_model.sh <model-repo-or-path> [outdir]
# Example: bash lessmore/score_model.sh Qwen/Qwen3-4B-Instruct-2507 /tmp/more-eval/base
#
# Requires the Halo vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0) or any environment
# with vllm 0.32.0 and the Halo checkout as the working directory.
set -euo pipefail

MODEL="${1:?usage: bash lessmore/score_model.sh <model> [outdir]}"
OUT="${2:-/tmp/more-allocation-eval/$(echo "$MODEL" | tr '/ ' '__')}"
PORT="${PORT:-8000}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python 2>/dev/null || command -v python3 2>/dev/null || true)}"
if [ -z "$PYTHON_BIN" ]; then echo "neither python nor python3 is on PATH"; exit 1; fi
mkdir -p "$OUT"

MODEL_START=$(date +%s)
echo "TIMING phase=model-start model=$MODEL unix=$MODEL_START"
vllm serve "$MODEL" --served-model-name eval-model --port "$PORT" --dtype auto --max-model-len 8192 \
  --gpu-memory-utilization 0.85 --enable-auto-tool-choice --tool-call-parser hermes --enable-prefix-caching \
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
READY_AT=$(date +%s)
echo "TIMING phase=server-ready model=$MODEL elapsed_seconds=$((READY_AT - MODEL_START)) unix=$READY_AT"

# The three official seeds are independent. Run them concurrently against the same server; each still evaluates the
# same 24 generated episodes, so the protocol and the scored rows are unchanged while the wall clock stays within the
# judges' budget. Every seed's stdout/stderr is preserved in its own eval.log.
PIDS=()
for SEED in 101 102 103; do
  mkdir -p "$OUT/seed-$SEED"
  "$PYTHON_BIN" evaluate.py --model eval-model --seed "$SEED" --episodes 24 \
    --base_url "http://localhost:$PORT/v1" --out "$OUT/seed-$SEED" > "$OUT/seed-$SEED/eval.log" 2>&1 &
  PIDS+=("$!")
done
FAILED=0
for PID in "${PIDS[@]}"; do
  wait "$PID" || FAILED=1
done
if [ "$FAILED" -ne 0 ]; then
  echo "one or more seed evaluations failed" >&2
  for SEED in 101 102 103; do echo "--- seed $SEED eval.log ---" >&2; tail -80 "$OUT/seed-$SEED/eval.log" >&2 || true; done
  exit 1
fi
for SEED in 101 102 103; do cat "$OUT/seed-$SEED/eval.log"; done
EVAL_DONE=$(date +%s)
echo "TIMING phase=eval-complete model=$MODEL eval_seconds=$((EVAL_DONE - READY_AT)) total_seconds=$((EVAL_DONE - MODEL_START)) unix=$EVAL_DONE"

"$PYTHON_BIN" - "$OUT" <<'PYEOF'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
rows = []
for seed in (101, 102, 103):
    metrics = json.loads((out / f"seed-{seed}" / "metrics.json").read_text())
    rows.append(metrics)
objectives = [row["mean_objective_score"] for row in rows]
episodes = sum(row["scored_episodes"] for row in rows)
exact = sum(row["exact_oracle_allocation_rate"] * row["scored_episodes"] for row in rows) / episodes
print(json.dumps({
    "episodes": episodes,
    "mean_objective_per_seed": objectives,
    "mean_objective": sum(objectives) / len(objectives),
    "exact_oracle_allocation_rate": exact,
}, indent=2))
PYEOF
