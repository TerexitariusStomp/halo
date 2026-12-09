#!/bin/bash
# v2 life-capacity battery for one GPT-OSS model on fresh canonical scenarios. SEEDS and TEMPERATURE env-overridable.
# Identical harness to the v28 baseline run; adds optional CHECKPOINT_SUBDIR pre-download
# for checkpoints inside a HF model repo (vLLM cannot serve a repo subdirectory).
set -uo pipefail
cd /repo
MODEL="${MODEL_ID:-Terexitarius2/more-life-capacity-gpt-oss-20b-v28-e1}"
CKPT="${CHECKPOINT_SUBDIR:-}"
OUT=/outputs/battery
mkdir -p "$OUT"

if [[ -n "$CKPT" ]]; then
  echo "DOWNLOADING $MODEL $CKPT"
  python3 - "$MODEL" "$CKPT" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
repo, ckpt = sys.argv[1], sys.argv[2]
path = snapshot_download(repo, allow_patterns=[f"{ckpt}/*"], local_dir="/tmp/mdl")
print("downloaded to", path)
PYEOF
  MODEL="/tmp/mdl/$CKPT"
fi
echo "SERVING $MODEL"

vllm serve "$MODEL" \
  --served-model-name eval-model "$MODEL" \
  --host 0.0.0.0 --port 8000 \
  --moe-backend triton \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py \
  --tool-call-parser gpt_oss_text \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py \
  --reasoning-parser openai_gptoss \
  --chat-template /repo/jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.85 > "$OUT/vllm.log" 2>&1 &
SERVER=$!
cleanup() { kill "$SERVER" 2>/dev/null || true; }
trap cleanup EXIT
READY=0
for i in $(seq 1 360); do
  if curl -sf http://localhost:8000/v1/models >/dev/null 2>&1; then echo SERVER_READY; READY=1; break; fi
  kill -0 $SERVER 2>/dev/null || { echo VLLM_DIED; tail -30 "$OUT/vllm.log"; exit 1; }
  sleep 5
done
if [[ "$READY" != 1 ]]; then
  echo VLLM_STARTUP_TIMEOUT
  tail -50 "$OUT/vllm.log"
  exit 1
fi

FAIL=0
for SEED in ${SEEDS:-101 102 103}; do
  mkdir -p "$OUT/seed-$SEED"
  echo "EVALUATING seed=$SEED episodes=24"
  if ! PYTHONPATH=/repo python3 evaluate.py --task life_capacity --model eval-model \
    --seed "$SEED" --episodes 24 --base_url http://localhost:8000/v1 \
    --max_workers 2 --max_turns 16 --max_tokens 768 --temperature ${TEMPERATURE:-0.7} --env_kwargs "{\"mandate\": \"${MANDATE:-full}\"}" \
    --out "$OUT/seed-$SEED" > "$OUT/seed-$SEED/eval.log" 2>&1; then
    FAIL=1
    tail -50 "$OUT/seed-$SEED/eval.log"
  fi
done
echo "EVAL_FAIL=$FAIL"
for SEED in ${SEEDS:-101 102 103}; do
  echo "--- seed $SEED metrics:"
  cat "$OUT/seed-$SEED/metrics.json" 2>/dev/null || tail -5 "$OUT/seed-$SEED/eval.log"
done
echo "=== PER-EPISODE OBJECTIVES ==="
python3 - "$OUT" <<'PYEOF'
import json, glob, sys
out = sys.argv[1]
rows = []
for f in sorted(glob.glob(f"{out}/seed-*/results.json")):
    seed = f.split("seed-")[1].split("/")[0]
    try:
        data = json.load(open(f))
    except Exception as e:
        print(seed, "unreadable", e); continue
    samples = data if isinstance(data, list) else data.get("samples", data.get("results", []))
    objs = []
    for s in samples:
        tr = (s.get("trajectory") or {}).get("info") or {}
        comp = tr.get("reward_components") or {}
        v = comp.get("reward/objective", s.get("reward"))
        if isinstance(v, (int, float)):
            objs.append(round(float(v), 4))
    print(f"seed {seed}: n={len(objs)} objectives={sorted(objs)}")
PYEOF

echo "UPLOADING RESULTS"
TAG=$(echo "${MODEL_ID}" | tr '/' '-')${CKPT:+-$CKPT}-t${TEMPERATURE:-0.7}-${MANDATE:-full}
for SEED in ${SEEDS:-101 102 103}; do
  for f in "$OUT/seed-$SEED/results.json" "$OUT/seed-$SEED/metrics.json"; do
    [ -e "$f" ] && hf buckets cp "$f" "hf://buckets/Terexitarius2/jobs-artifacts/battery-results/${TAG}/seed-$SEED-$(basename $f)" 2>&1 | tail -1
  done
done
exit "$FAIL"
