"""Modal pipeline for the deliberation-restoration SFT continuation.

One H100 function: extract the committed repo, materialize checkpoint-100 (persisted in the
volume across retries), train the LoRA continuation, streaming-merge the adapter into a
servable checkpoint, upload to the Hub. Everything of value lands in the volume or the Hub,
so a failure at any step loses nothing irreproducible.

Deploy/run:  modal run lessmore/jobs/modal_deliberate_train.py
Prereq:      bash lessmore/jobs/modal_upload_repo.sh   (puts the git-archive tarball in the volume)
"""

import subprocess

import modal

app = modal.App("more-deliberate-sft")

image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
volume = modal.Volume.from_name("more-deliberate-training", create_if_missing=True)
hf_secret = modal.Secret.from_name("hf-token-deliberate")


@app.function(image=image, gpu="H100", timeout=5 * 3600, volumes={"/outputs": volume}, secrets=[hf_secret])
def train() -> None:
    steps = [
        ("extract repo", ["bash", "-c", "mkdir -p /repo && tar -xzf /outputs/repo-snapshot.tar.gz -C /repo"]),
        ("materialize checkpoint-100", ["python3", "/repo/lessmore/jobs/fetch_ckpt100.py"]),
        ("stage checkpoint", ["bash", "-c", "[ -d /workspace/ckpt100 ] || cp -r /outputs/ckpt100-root/checkpoint-100 /workspace/ckpt100"]),
        (
            "train",
            [
                "bash",
                "-c",
                "cd /repo && PYTHONPATH=/repo python scripts/training/sft.py configs/life_capacity_sft_gptoss_deliberate.yaml",
            ],
        ),
        (
            "merge adapter",
            [
                "bash",
                "-c",
                "cd /repo && ADAPTER=/outputs/deliberate-adapter; "
                "if [ ! -f $ADAPTER/adapter_model.safetensors ]; then "
                "CHILD=$(ls -d $ADAPTER/checkpoint-* 2>/dev/null | sort -V | tail -1); "
                "[ -n "$CHILD" ] && ADAPTER=$CHILD; fi; "
                "echo merging from $ADAPTER; "
                "PYTHONPATH=/repo python scripts/after_training/merge_peft_adapters.py "
                "--adapter_dir $ADAPTER --output_dir /outputs/deliberate-merged --streaming",
            ],
        ),
        ("upload", ["python3", "/repo/lessmore/jobs/upload_merged.py"]),
    ]
    for name, cmd in steps:
        print(f"== deliberate-sft: {name} ==", flush=True)
        subprocess.run(cmd, check=True)
    print("== deliberate-sft: done ==", flush=True)


@app.local_entrypoint()
def main() -> None:
    train.remote()
