#!/usr/bin/env bash
# In-job pipeline for the deliberation-restoration SFT continuation. Runs inside the Halo
# hopper image on one H200: materialize checkpoint-100, train the LoRA continuation, merge
# the adapter into a servable checkpoint, upload to the Hub. Runtime estimate 3-6 hours.
set -euo pipefail
cd /repo

echo "== deliberate-sft: materializing checkpoint-100 =="
python3 lessmore/jobs/fetch_ckpt100.py
# The trainer expects the checkpoint contents flat at /workspace/ckpt100.
[ -d /workspace/ckpt100 ] || cp -r /outputs/ckpt100-root/checkpoint-100 /workspace/ckpt100

echo "== deliberate-sft: training =="
PYTHONPATH=/repo python scripts/training/sft.py configs/life_capacity_sft_gptoss_deliberate.yaml

echo "== deliberate-sft: merging adapter =="
# The save is a native EP expert-LoRA adapter; the streaming merge folds it into a servable HF checkpoint.
PYTHONPATH=/repo python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir /outputs/deliberate-adapter \
  --output_dir /outputs/deliberate-merged --streaming

echo "== deliberate-sft: uploading =="
python3 lessmore/jobs/upload_merged.py
echo "== deliberate-sft: done =="
