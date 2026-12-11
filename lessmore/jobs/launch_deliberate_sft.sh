#!/usr/bin/env bash
# Launch the deliberation-restoration SFT continuation on Hugging Face Jobs.
# COSTS CREDITS — run only with the participant's explicit approval.
# Usage: bash lessmore/jobs/launch_deliberate_sft.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO_EXPORT=$(mktemp -d)
git archive HEAD | tar -x -C "$REPO_EXPORT"
trap 'rm -rf "$REPO_EXPORT"' EXIT
hf jobs run --detach \
  --name more-deliberate-sft \
  --flavor h200 \
  --timeout 10h \
  --secrets HF_TOKEN \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HOME=/workspace/hf-cache \
  -v "$REPO_EXPORT":/repo:ro \
  -v hf://buckets/Terexitarius2/jobs-artifacts:/outputs \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
  bash /repo/lessmore/jobs/deliberate_sft_job.sh
