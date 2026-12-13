"""Modal pipeline v3: budget-neutral revision continuation, one H100 function.

Same shape as v2 but revision traces are full-spend misplacements whose corrections move
credits instead of adding them, attacking the overspend-invalidation zeros measured in v2.

Run:  modal run --detach lessmore/jobs/modal_deliberate_train_v3.py
"""

import subprocess

import modal

app = modal.App("more-deliberate-sft-v3")

image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
volume = modal.Volume.from_name("more-deliberate-training", create_if_missing=True)
hf_secret = modal.Secret.from_name("hf-token-deliberate")


@app.function(image=image, gpu="H100", timeout=6 * 3600, volumes={"/outputs": volume}, secrets=[hf_secret])
def train() -> None:
    steps = [
        ("extract repo", ["bash", "-c", "mkdir -p /repo && tar -xzf /outputs/repo-snapshot-v3.tar.gz -C /repo"]),
        ("stage checkpoint", ["bash", "-c", "[ -d /workspace/ckpt100 ] || cp -r /outputs/ckpt100-root/checkpoint-100 /workspace/ckpt100"]),
        (
            "train",
            [
                "bash",
                "-c",
                "cd /repo && PYTHONPATH=/repo python scripts/training/sft.py configs/life_capacity_sft_gptoss_deliberate_v3.yaml",
            ],
        ),
    ]
    for name, cmd in steps:
        print(f"== deliberate-sft-v3: {name} ==", flush=True)
        subprocess.run(cmd, check=True)
    volume.commit()
    print("== deliberate-sft-v3: done ==", flush=True)


@app.local_entrypoint()
def main() -> None:
    train.remote()
