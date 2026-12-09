#!/usr/bin/env bash
# Reproduce the submitted internalize-v3 checkpoint-100 training continuation on one Docker GPU host.
# The run warm-resumes public checkpoint-30 of Terexitarius2/more-gptoss-grpo-main-v1, restores its
# resume adapter and scheduler state, and trains 100 further steps on the 75% blank-mandate mixture.
# Runtime is hours, not minutes. Requires Docker, two visible GPUs, scratch disk, and WHITECIRCLE_API_KEY.
# Smoke override, not the exact reproduction: MAX_STEPS=1 MIN_BYTES=20000000000 bash lessmore/reproduce_training.sh
set -euo pipefail
cd "$(dirname "$0")/.."
TRAIN_IMAGE="${HALO_TRAINING_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}"
VLLM_IMAGE="${HALO_VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}"
SCRATCH="${HALO_SCRATCH:-/tmp/halo-more-gptoss-training}"
PORT="${PORT:-8000}"
VLLM_GPU="${VLLM_GPU:-0}"
TRAINER_GPU="${TRAINER_GPU:-1}"
MIN_BYTES="${MIN_BYTES:-96636764160}"
SUFFIX="$$"
VLLM_NAME="more-gptoss-repro-vllm-$SUFFIX"
TRAINER_NAME="more-gptoss-repro-trainer-$SUFFIX"
RUN_DIR="$SCRATCH/reproduce-training-$SUFFIX"
CACHE_DIR="$SCRATCH/hf-cache"
INIT_DIR="$SCRATCH/ckpt30-init"
OUTPUT_PARENT="$SCRATCH/outputs"
OUTPUT_DIR="/outputs/more-gptoss-grpo"
HOST_OUTPUT_DIR="$OUTPUT_PARENT/more-gptoss-grpo"
TRAINER_SCRIPT="$RUN_DIR/run_trainer.sh"
fail() { echo "reproduce_training: $*" >&2; exit 1; }
command -v docker >/dev/null 2>&1 || fail "docker is required"
command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi is required"
GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')
[ "${GPUS:-0}" -ge 2 ] || fail "at least 2 visible GPUs are required; found ${GPUS:-0}"
[ -n "${WHITECIRCLE_API_KEY:-}" ] || fail "WHITECIRCLE_API_KEY must be set for the exact reward recipe"
mkdir -p "$RUN_DIR" "$CACHE_DIR" "$INIT_DIR" "$HOST_OUTPUT_DIR" "$SCRATCH/tmp"
AVAIL=$(df -PB1 "$SCRATCH" | awk 'NR==2 {print $4}')
[ "${AVAIL:-0}" -ge "$MIN_BYTES" ] || fail "scratch $SCRATCH has ${AVAIL:-0} bytes free; need at least $MIN_BYTES"
echo "reproduce_training: downloading public checkpoint-30"
docker run --rm -e HF_HOME=/root/.cache/huggingface \
  -v "$CACHE_DIR:/root/.cache/huggingface" -v "$SCRATCH:$SCRATCH" \
  "$VLLM_IMAGE" python3 -c "from huggingface_hub import snapshot_download; repo='Terexitarius2/more-gptoss-grpo-main-v1'; snapshot_download(repo, allow_patterns=['checkpoint-30/*'], local_dir='$INIT_DIR'); snapshot_download(repo, allow_patterns=['checkpoint-30/*'], local_dir='$HOST_OUTPUT_DIR'); print('checkpoint-30 materialized')"
OVERRIDE_TEXT=""
if [ -n "${MAX_STEPS:-}" ]; then case "$MAX_STEPS" in (*[!0-9]*|'') fail "MAX_STEPS must be a positive integer" ;; esac; OVERRIDE_TEXT="--max_steps=$MAX_STEPS"; fi
cat > "$TRAINER_SCRIPT" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd /workspace
torchrun --nproc_per_node=1 train_more_allocation.py configs/more_allocation_grpo_gptoss.yaml --rollout_server_url=http://localhost:$PORT --output_dir=$OUTPUT_DIR --report_to=none --resume_from_checkpoint=$OUTPUT_DIR/checkpoint-30 $OVERRIDE_TEXT
EOF
cleanup() { docker rm -f "$TRAINER_NAME" >/dev/null 2>&1 || true; docker rm -f "$VLLM_NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT
echo "reproduce_training: starting vLLM on GPU $VLLM_GPU"
docker run -d --rm --name "$VLLM_NAME" --gpus all --network host --ipc host --shm-size=64g --ulimit memlock=-1 --ulimit stack=67108864 \
  -e CUDA_VISIBLE_DEVICES="$VLLM_GPU" -e VLLM_SERVER_DEV_MODE=1 -e VLLM_USE_V2_MODEL_RUNNER -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
  -e NCCL_DEBUG=WARN -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket -e NCCL_P2P_LEVEL=NVL -e NCCL_SOCKET_IFNAME='^docker,veth' \
  -e HF_HOME=/root/.cache/huggingface -v "$CACHE_DIR:/root/.cache/huggingface" -v "$SCRATCH:$SCRATCH" -v "$PWD:/workspace:ro" \
  "$VLLM_IMAGE" "$INIT_DIR/checkpoint-30" \
  --served-model-name target "$INIT_DIR/checkpoint-30" Terexitarius2/more-life-capacity-gpt-oss-20b-v28-e1 \
  --port "$PORT" --dtype auto --max-model-len 8192 --gpu-memory-utilization 0.85 \
  --weight-transfer-config '{"backend":"nccl"}' --moe-backend triton --enable-return-routed-experts \
  --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching --enable-auto-tool-choice \
  --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss \
  --chat-template /workspace/jinja-templates/gpt-oss/gpt-oss-harmony.jinja > "$RUN_DIR/vllm-docker.log" 2>&1
echo "reproduce_training: waiting for vLLM"
READY=0
for _ in $(seq 1 240); do
  if curl -sf "http://localhost:$PORT/v1/models" 2>/dev/null | grep -q target; then READY=1; break; fi
  docker inspect -f '{{.State.Running}}' "$VLLM_NAME" 2>/dev/null | grep -q true || { docker logs "$VLLM_NAME" > "$RUN_DIR/vllm.log" 2>&1 || true; fail "vLLM exited; see $RUN_DIR/vllm.log"; }
  sleep 5
done
[ "$READY" = 1 ] || fail "vLLM did not become ready within 20 minutes"
echo "reproduce_training: starting trainer on GPU $TRAINER_GPU"
set +e
docker run --rm --name "$TRAINER_NAME" --gpus all --network host --ipc host --shm-size=128g --ulimit memlock=-1 --ulimit stack=67108864 \
  -e CUDA_VISIBLE_DEVICES="$TRAINER_GPU" -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e WHITECIRCLE_API_KEY \
  -e NCCL_DEBUG=WARN -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket -e NCCL_SOCKET_IFNAME='^docker,veth' \
  -e HF_HOME=/root/.cache/huggingface -e HF_DATASETS_CACHE=/root/.cache/huggingface/datasets -e TMPDIR="$SCRATCH/tmp" \
  -v "$PWD:/workspace:ro" -v "$CACHE_DIR:/root/.cache/huggingface" -v "$SCRATCH:$SCRATCH" -v "$OUTPUT_PARENT:/outputs" -w /workspace \
  "$TRAIN_IMAGE" bash "$TRAINER_SCRIPT" > "$RUN_DIR/trainer.log" 2>&1
STATUS=$?
set -e
cat "$RUN_DIR/trainer.log"
[ "$STATUS" -eq 0 ] || fail "trainer failed with exit status $STATUS; full log at $RUN_DIR/trainer.log"
[ -f "$HOST_OUTPUT_DIR/checkpoint-100/model.safetensors.index.json" ] || [ -n "${MAX_STEPS:-}" ] || fail "checkpoint-100 was not written under $HOST_OUTPUT_DIR"
echo "reproduce_training: complete"
echo "reproduce_training: checkpoints: $HOST_OUTPUT_DIR"
echo "reproduce_training: evaluate with: bash lessmore/score_model.sh --model $HOST_OUTPUT_DIR/checkpoint-100 --seeds 101,102,103 --episodes 24"
