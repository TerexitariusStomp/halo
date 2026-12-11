#!/usr/bin/env bash
# Launch the post-training evaluation battery on Hugging Face Jobs.
# COSTS CREDITS — run only after the merged model is verified servable.
# Usage: bash lessmore/jobs/launch_deliberate_eval.sh [model-repo]
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL="${1:-Terexitarius2/more-gptoss-deliberate-v1}"
REPO_EXPORT=$(mktemp -d)
git archive HEAD | tar -x -C "$REPO_EXPORT"
trap 'rm -rf "$REPO_EXPORT"' EXIT
hf jobs run --detach \
  --name more-deliberate-eval \
  --flavor h200 \
  --timeout 8h \
  --secrets HF_TOKEN \
  -e EVAL_MODEL="$MODEL" \
  -e HF_HOME=/workspace/hf-cache \
  -v "$REPO_EXPORT":/repo:ro \
  -v hf://buckets/Terexitarius2/jobs-artifacts:/outputs \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -- \
  bash /repo/lessmore/jobs/deliberate_eval_job.sh
