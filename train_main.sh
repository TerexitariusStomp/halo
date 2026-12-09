#!/bin/bash
set -uo pipefail
cd /repo
export DIST_NCCL_TIMEOUT_MINUTES=60
URL="http://${HF_NETWORK_GROUP_PREFIX}vllm:8000"
echo "rollout server url: $URL"
for i in $(seq 1 360); do
  if curl -s --max-time 5 "$URL/v1/models" 2>/dev/null | grep -q target; then
    echo SERVER_READY; break
  fi
  sleep 10
done

# Background checkpoint upload loop: every 20 minutes push whatever checkpoints exist,
# so an early manual stop never loses more than 20 minutes of saving.
(
  while true; do
    sleep 1200
    python3 - <<'PY' 2>/dev/null
import os
from huggingface_hub import HfApi
try:
    api = HfApi(token=os.environ["HF_TOKEN"])
    repo = os.environ.get("OUT_REPO", "Terexitarius2/more-gptoss-grpo-internalize-v3")
    api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
    if os.path.isdir("/outputs/more-gptoss-grpo"):
        api.upload_folder(folder_path="/outputs/more-gptoss-grpo", repo_id=repo, repo_type="model")
        print("PERIODIC UPLOAD done", flush=True)
except Exception as exc:
    print("periodic upload failed:", exc, flush=True)
PY
  done
) &
UPLOADER=$!


echo "DOWNLOADING checkpoint-30 for warm resume"
mkdir -p /outputs/more-gptoss-grpo
python3 - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("Terexitarius2/more-gptoss-grpo-main-v1", allow_patterns=["checkpoint-30/*"], local_dir="/outputs/more-gptoss-grpo")
print("resume checkpoint downloaded")
PY

torchrun --nproc_per_node=1 train_more_allocation.py \
  configs/more_allocation_grpo_gptoss.yaml \
  --rollout_server_url="$URL" \
  --resume_from_checkpoint=/outputs/more-gptoss-grpo/checkpoint-30
echo "TRAINER_EXIT=$?"

kill $UPLOADER 2>/dev/null
echo "=== FINAL UPLOAD ==="
python3 - <<'PY'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
repo = os.environ.get("OUT_REPO", "Terexitarius2/more-gptoss-grpo-internalize-v3")
api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
if os.path.isdir("/outputs/more-gptoss-grpo"):
    api.upload_folder(folder_path="/outputs/more-gptoss-grpo", repo_id=repo, repo_type="model")
    print("UPLOADED to", repo)
else:
    print("NO OUTPUT DIR FOUND")
PY
echo "=== DONE ==="
