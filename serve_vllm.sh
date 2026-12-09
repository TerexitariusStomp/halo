#!/bin/bash
set -euo pipefail
if [ ! -d /tmp/ckpt30-init/checkpoint-30 ]; then
  echo "DOWNLOADING checkpoint-30 init weights"
  python3 - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("Terexitarius2/more-gptoss-grpo-main-v1", allow_patterns=["checkpoint-30/*"], local_dir="/tmp/ckpt30-init")
print("init weights downloaded")
PY
fi
MODEL="${MODEL_PATH:-/tmp/ckpt30-init/checkpoint-30}"

vllm serve "$MODEL" \
  --served-model-name target "$MODEL" "Terexitarius2/more-life-capacity-gpt-oss-20b-v28-e1" \
  --host 0.0.0.0 --port 8000 \
  --weight-transfer-config '{"backend": "nccl"}' \
  --moe-backend triton \
  --enable-return-routed-experts \
  --return-tokens-as-token-ids \
  --logprobs-mode processed_logprobs \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py \
  --tool-call-parser gpt_oss_text \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py \
  --reasoning-parser openai_gptoss \
  --chat-template /repo/jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85
