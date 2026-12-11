from huggingface_hub import snapshot_download

snapshot_download(
    "Terexitarius2/more-gptoss-grpo-internalize-v3",
    allow_patterns=["checkpoint-100/*"],
    local_dir="/workspace/ckpt100-root",
)
print("checkpoint-100 materialized")
