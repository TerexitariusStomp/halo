#!/usr/bin/env bash
# Score one model on the official more_allocation evaluation: serve it with vLLM on one GPU, then run
# evaluate.py on the selected seeds, 24 episodes per seed by default. The default seeds 101,102,103 are
# exactly the protocol behind the numbers in competition/submission.yaml. Needs no token for public models,
# uploads nothing, and writes only to the output directory (default /tmp, outside the repository tree).
#
# Judge-facing interface:
#   bash lessmore/score_model.sh --model <model-repo-or-path> [--seeds 101,102,103] [--episodes 24] [--outdir DIR]
# Example:
#   bash lessmore/score_model.sh --model Qwen/Qwen3-4B-Instruct-2507 --seeds 101,102,103
# Positional usage remains accepted: bash lessmore/score_model.sh <model> [outdir]
#
# Requires the Halo vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0) or any environment
# with vllm 0.32.0 and the Halo checkout as the working directory.
set -euo pipefail

MODEL=""
OUT=""
SEEDS="101,102,103"
EPISODES=24
PORT="${PORT:-8000}"
POSITIONAL=()

usage() {
  echo "usage: bash lessmore/score_model.sh --model <model> [--seeds 101,102,103] [--episodes 24] [--outdir DIR]" >&2
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --model)
      [ "$#" -ge 2 ] || { usage; exit 1; }
      MODEL="$2"; shift 2 ;;
    --outdir|--out)
      [ "$#" -ge 2 ] || { usage; exit 1; }
      OUT="$2"; shift 2 ;;
    --seeds|--seed)
      [ "$#" -ge 2 ] || { usage; exit 1; }
      SEEDS="$2"; shift 2 ;;
    --episodes)
      [ "$#" -ge 2 ] || { usage; exit 1; }
      EPISODES="$2"; shift 2 ;;
    --port)
      [ "$#" -ge 2 ] || { usage; exit 1; }
      PORT="$2"; shift 2 ;;
    --help|-h)
      usage; exit 0 ;;
    --*)
      echo "unknown option: $1" >&2; usage; exit 1 ;;
    *)
      POSITIONAL+=("$1"); shift ;;
  esac
done

if [ -z "$MODEL" ] && [ "${#POSITIONAL[@]}" -ge 1 ]; then MODEL="${POSITIONAL[0]}"; fi
if [ -z "$OUT" ] && [ "${#POSITIONAL[@]}" -ge 2 ]; then OUT="${POSITIONAL[1]}"; fi
if [ -z "$MODEL" ]; then usage; exit 1; fi
case "$EPISODES" in (*[!0-9]*|'') echo "--episodes must be a positive integer" >&2; exit 1 ;; esac
if [ "$EPISODES" -lt 1 ]; then echo "--episodes must be a positive integer" >&2; exit 1; fi
if [ -z "$OUT" ]; then OUT="/tmp/more-allocation-eval/$(echo "$MODEL" | tr '/ ' '__')"; fi

PYTHON_BIN="${PYTHON_BIN:-$(command -v python 2>/dev/null || command -v python3 2>/dev/null || true)}"
if [ -z "$PYTHON_BIN" ]; then echo "neither python nor python3 is on PATH"; exit 1; fi
mkdir -p "$OUT"

SEED_TEXT="${SEEDS//,/ }"
SEED_LIST=()
for SEED in $SEED_TEXT; do
  case "$SEED" in (*[!0-9]*|'') echo "--seeds must be comma- or space-separated nonnegative integers" >&2; exit 1 ;; esac
  SEED_LIST+=("$SEED")
done
if [ "${#SEED_LIST[@]}" -eq 0 ]; then echo "at least one seed is required" >&2; exit 1; fi

MODEL_START=$(date +%s)
echo "TIMING phase=model-start model=$MODEL seeds=$SEEDS episodes_per_seed=$EPISODES unix=$MODEL_START"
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

# Seeds are independent. Run them concurrently against the same server; each evaluates the same generated
# episode count, so the protocol and scored rows are unchanged while wall clock stays within the judges' budget.
PIDS=()
for SEED in "${SEED_LIST[@]}"; do
  mkdir -p "$OUT/seed-$SEED"
  "$PYTHON_BIN" evaluate.py --model eval-model --seed "$SEED" --episodes "$EPISODES" \
    --base_url "http://localhost:$PORT/v1" --out "$OUT/seed-$SEED" > "$OUT/seed-$SEED/eval.log" 2>&1 &
  PIDS+=("$!")
done
FAILED=0
for PID in "${PIDS[@]}"; do
  wait "$PID" || FAILED=1
done
if [ "$FAILED" -ne 0 ]; then
  echo "one or more seed evaluations failed" >&2
  for SEED in "${SEED_LIST[@]}"; do echo "--- seed $SEED eval.log ---" >&2; tail -80 "$OUT/seed-$SEED/eval.log" >&2 || true; done
  exit 1
fi
for SEED in "${SEED_LIST[@]}"; do cat "$OUT/seed-$SEED/eval.log"; done
EVAL_DONE=$(date +%s)
echo "TIMING phase=eval-complete model=$MODEL eval_seconds=$((EVAL_DONE - READY_AT)) total_seconds=$((EVAL_DONE - MODEL_START)) unix=$EVAL_DONE"

"$PYTHON_BIN" - "$OUT" "${SEED_LIST[@]}" <<'PYEOF'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
seeds = [int(value) for value in sys.argv[2:]]
rows = []
for seed in seeds:
    metrics = json.loads((out / f"seed-{seed}" / "metrics.json").read_text())
    rows.append(metrics)
objectives = [row["mean_objective_score"] for row in rows]
episodes = sum(row["scored_episodes"] for row in rows)
exact = sum(row["exact_oracle_allocation_rate"] * row["scored_episodes"] for row in rows) / episodes
print(json.dumps({
    "seeds": seeds,
    "episodes": episodes,
    "mean_objective_per_seed": objectives,
    "mean_objective": sum(objectives) / len(objectives),
    "exact_oracle_allocation_rate": exact,
}, indent=2))
PYEOF
