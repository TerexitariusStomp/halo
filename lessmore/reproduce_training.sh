#!/usr/bin/env bash
# Reproduce the GRPO training half of the submitted model on one Docker GPU host.
#
# Halo environmental GRPO needs two containers side by side: the pinned Halo vLLM serving image (for
# rollouts and NCCL weight sync) and the pinned Halo training image. This script is the one-command driver
# for that pair. It mirrors docker-compose.vllm.yml deliberately: host networking, host IPC, every GPU
# allocated to both containers, and disjoint CUDA_VISIBLE_DEVICES because cross-container P2P weight sync
# breaks when devices are hidden with --gpus device=N.
#
# Default exact recipe: serve Terexitarius2/more-qwen-sft-merged on GPU 0, train the LoRA GRPO recipe on
# GPU 1 for the config's 400 steps at seed 17, then merge the highest checkpoint into a standalone model.
# Runtime is hours, not minutes; retraining is explicitly outside the judges' 30-minute harness budget.
#
# Requirements: Docker with NVIDIA support, at least 2 visible GPUs, enough scratch disk (35 GiB default
# preflight), and WHITECIRCLE_API_KEY in the environment because the exact reward recipe includes the
# White Circle integrity term. Judges can use their own partner credential. The key is forwarded into the
# trainer container only; it is never printed or written. Outputs stay under HALO_SCRATCH (outside the
# repository). Set HALO_SCRATCH to a large volume before running.
#
# Usage: bash lessmore/reproduce_training.sh
# Useful test override (not the exact reproduction): MAX_STEPS=5 bash lessmore/reproduce_training.sh
set -euo pipefail

cd "$(dirname "$0")/.."

TRAIN_IMAGE="${HALO_TRAINING_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}"
VLLM_IMAGE="${HALO_VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}"
SCRATCH="${HALO_SCRATCH:-/tmp/halo-more-allocation-training}"
PORT="${PORT:-8000}"
VLLM_GPU="${VLLM_GPU:-0}"
TRAINER_GPU="${TRAINER_GPU:-1}"
MIN_BYTES="${MIN_BYTES:-37580963840}"  # 35 GiB
SUFFIX="$$"
VLLM_NAME="more-alloc-repro-vllm-$SUFFIX"
TRAINER_NAME="more-alloc-repro-trainer-$SUFFIX"
RUN_DIR="$SCRATCH/reproduce-training-$SUFFIX"
CACHE_DIR="$SCRATCH/hf-cache"
CONFIG_OUT="$RUN_DIR/more_allocation_grpo_repro.yaml"
TRAINER_SCRIPT="$RUN_DIR/run_trainer.sh"
OUTPUT_DIR="$RUN_DIR/outputs/grpo"
MERGED_DIR="$RUN_DIR/outputs/grpo-merged"

fail() { echo "reproduce_training: $*" >&2; exit 1; }

command -v docker >/dev/null 2>&1 || fail "docker is required"
command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi is required"
GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')
[ "${GPUS:-0}" -ge 2 ] || fail "at least 2 visible GPUs are required (vLLM plus trainer); found ${GPUS:-0}"
[ -n "${WHITECIRCLE_API_KEY:-}" ] || fail "WHITECIRCLE_API_KEY must be set for the exact reward recipe"
if [ -n "${MAX_STEPS:-}" ]; then
  case "$MAX_STEPS" in (*[!0-9]*|'') fail "MAX_STEPS must be a positive integer" ;; esac
  [ "$MAX_STEPS" -ge 1 ] || fail "MAX_STEPS must be a positive integer"
fi
mkdir -p "$RUN_DIR" "$CACHE_DIR" "$OUTPUT_DIR" "$SCRATCH/tmp"
AVAIL=$(df -PB1 "$SCRATCH" | awk 'NR==2 {print $4}')
[ "${AVAIL:-0}" -ge "$MIN_BYTES" ] || fail "scratch $SCRATCH has ${AVAIL:-0} bytes free; need at least $MIN_BYTES"

# The committed config is also used on HF Jobs where the checkout is /repo. On this host it is /workspace.
sed 's|/repo|/workspace|g' configs/more_allocation_grpo_main.yaml > "$CONFIG_OUT"

OVERRIDE_TEXT=""
if [ -n "${MAX_STEPS:-}" ]; then OVERRIDE_TEXT="--max_steps=$MAX_STEPS"; fi
Q_CONFIG=$(printf '%q' "$CONFIG_OUT")
Q_OUTPUT=$(printf '%q' "$OUTPUT_DIR")
Q_MERGED=$(printf '%q' "$MERGED_DIR")
{
  echo '#!/usr/bin/env bash'
  echo 'set -euo pipefail'
  echo "torchrun --nproc_per_node=1 train_more_allocation.py $Q_CONFIG --rollout_server_url=http://localhost:$PORT --output_dir=$Q_OUTPUT --report_to=none $OVERRIDE_TEXT"
  echo 'ADAPTER=""'
  echo "for path in $Q_OUTPUT/checkpoint-*; do"
  echo '  [ -d "$path" ] && ADAPTER="$path"'
  echo 'done'
  echo "if [ -z \"\$ADAPTER\" ] && [ -f $Q_OUTPUT/adapter_model.safetensors ]; then"
  echo "  ADAPTER=$Q_OUTPUT"
  echo 'fi'
  echo '[ -n "$ADAPTER" ] || { echo "no adapter checkpoint found after training" >&2; exit 1; }'
  echo "python scripts/after_training/merge_peft_adapters.py --adapter_dir \"\$ADAPTER\" --output_dir $Q_MERGED"
} > "$TRAINER_SCRIPT"

cleanup() {
  docker rm -f "$TRAINER_NAME" >/dev/null 2>&1 || true
  docker rm -f "$VLLM_NAME" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "reproduce_training: starting vLLM container $VLLM_NAME on GPU $VLLM_GPU"
docker run -d --rm --name "$VLLM_NAME" --gpus all --network host --ipc host \
  --shm-size=64g --ulimit memlock=-1 --ulimit stack=67108864 \
  -e CUDA_VISIBLE_DEVICES="$VLLM_GPU" \
  -e VLLM_SERVER_DEV_MODE=1 \
  -e VLLM_USE_V2_MODEL_RUNNER \
  -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
  -e NCCL_DEBUG=WARN -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket -e NCCL_P2P_LEVEL=NVL \
  -e NCCL_SOCKET_IFNAME='^docker,veth' \
  -e HF_HOME="/root/.cache/huggingface" \
  -v "$CACHE_DIR:/root/.cache/huggingface" \
  -v "$SCRATCH:$SCRATCH" \
  "$VLLM_IMAGE" \
  Terexitarius2/more-qwen-sft-merged --port "$PORT" --dtype auto --max-model-len 8192 \
  --gpu-memory-utilization 0.85 \
  --weight-transfer-config '{"backend":"nccl"}' --moe-backend triton \
  --return-tokens-as-token-ids --logprobs-mode processed_logprobs \
  --enable-auto-tool-choice --tool-call-parser hermes --enable-prefix-caching \
  > "$RUN_DIR/vllm-docker.log" 2>&1

echo "reproduce_training: waiting for http://localhost:$PORT/health (container log: docker logs $VLLM_NAME)"
for _ in $(seq 1 240); do
  if curl -sf "http://localhost:$PORT/health" >/dev/null 2>&1; then break; fi
  if ! docker inspect -f '{{.State.Running}}' "$VLLM_NAME" 2>/dev/null | grep -q true; then
    docker logs "$VLLM_NAME" > "$RUN_DIR/vllm.log" 2>&1 || true
    fail "vLLM exited before becoming healthy; see $RUN_DIR/vllm.log"
  fi
  sleep 5
done
curl -sf "http://localhost:$PORT/health" >/dev/null 2>&1 || fail "vLLM did not become healthy within 20 minutes"

echo "reproduce_training: starting trainer container $TRAINER_NAME on GPU $TRAINER_GPU"
set +e
docker run --rm --name "$TRAINER_NAME" --gpus all --network host --ipc host \
  --shm-size=128g --ulimit memlock=-1 --ulimit stack=67108864 \
  -e CUDA_VISIBLE_DEVICES="$TRAINER_GPU" \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e WHITECIRCLE_API_KEY \
  -e NCCL_DEBUG=WARN -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket \
  -e NCCL_SOCKET_IFNAME='^docker,veth' \
  -e HF_HOME=/root/.cache/huggingface \
  -e HF_DATASETS_CACHE=/root/.cache/huggingface/datasets \
  -e HALO_DATA_ROOT="$SCRATCH" \
  -e TMPDIR="$SCRATCH/tmp" \
  -v "$PWD:/workspace:ro" \
  -v "$CACHE_DIR:/root/.cache/huggingface" \
  -v "$SCRATCH:$SCRATCH" \
  -w /workspace \
  "$TRAIN_IMAGE" \
  bash "$TRAINER_SCRIPT" > "$RUN_DIR/trainer.log" 2>&1
STATUS=$?
set -e

cat "$RUN_DIR/trainer.log"
if [ "$STATUS" -ne 0 ]; then
  fail "trainer failed with exit status $STATUS; full log at $RUN_DIR/trainer.log"
fi
[ -f "$MERGED_DIR/model.safetensors.index.json" ] || [ -f "$MERGED_DIR/model.safetensors" ] || \
  fail "merged model was not written under $MERGED_DIR"

echo "reproduce_training: complete"
echo "reproduce_training: adapter/checkpoints: $OUTPUT_DIR"
echo "reproduce_training: merged model: $MERGED_DIR"
echo "reproduce_training: evaluate it with: bash lessmore/score_model.sh --model $MERGED_DIR --seeds 101,102,103 --episodes 24"
