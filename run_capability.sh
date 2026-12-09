#!/bin/bash
# General-capability regression screen: serve one GPT-OSS model, run the fixed capability battery.
set -uo pipefail
cd /repo
MODEL="${MODEL_ID:-Terexitarius2/more-life-capacity-gpt-oss-20b-v28-e1}"
CKPT="${CHECKPOINT_SUBDIR:-}"
OUT=/outputs/capability
mkdir -p "$OUT"

if [[ -n "$CKPT" ]]; then
  echo "DOWNLOADING $MODEL $CKPT"
  python3 - "$MODEL" "$CKPT" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
repo, ckpt = sys.argv[1], sys.argv[2]
snapshot_download(repo, allow_patterns=[f"{ckpt}/*"], local_dir="/tmp/mdl")
print("downloaded")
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
  --max-model-len 8192 \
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
[[ "$READY" == 1 ]] || { echo VLLM_STARTUP_TIMEOUT; tail -50 "$OUT/vllm.log"; exit 1; }

PYTHONPATH=/repo python3 lessmore/general_capability_eval.py --model eval-model \
  --base_url http://localhost:8000/v1 --out "$OUT/cap" --battery standard > "$OUT/cap.log" 2>&1
FAIL=$?
echo "CAP_EVAL_EXIT=$FAIL"
echo "--- capability results:"
cat "$OUT/cap/"*.json 2>/dev/null | head -60 || tail -30 "$OUT/cap.log"
exit $FAIL
