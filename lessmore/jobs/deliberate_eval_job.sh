#!/usr/bin/env bash
# In-job evaluation of the deliberation-restored model on the life_capacity battery.
# Serves the merged model with vLLM and runs evaluate.py on seeds 101-106, 24 episodes each,
# matching the committed headline-battery protocol exactly. Results land in /outputs.
set -euo pipefail
cd /repo
MODEL="${EVAL_MODEL:-Terexitarius2/more-gptoss-deliberate-v1}"
OUT="/outputs/deliberate-eval-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
echo "== deliberate-eval: scoring $MODEL on seeds 101-106 =="
bash lessmore/score_model.sh --model "$MODEL" --seeds 101,102,103,104,105,106 --episodes 24 --outdir "$OUT"
echo "== deliberate-eval: done; results under $OUT =="
