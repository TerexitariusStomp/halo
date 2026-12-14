"""Modal pipeline: corrective general-conversation continuation of deliberate-v2, one H100.

Same shape as the deliberate v3 job but the base is deliberate-v2-merged and the mixture is
the authored honest-register chat corrective with allocation replay.

Run:  modal run --detach lessmore/jobs/modal_chat_corrective_train.py
"""

import subprocess

import modal

app = modal.App("more-chat-corrective-sft-v4-v2")

image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
volume = modal.Volume.from_name("more-deliberate-training", create_if_missing=True)
hf_secret = modal.Secret.from_name("hf-token-deliberate")


@app.function(image=image, gpu="H100", timeout=6 * 3600, volumes={"/outputs": volume}, secrets=[hf_secret])
def train() -> None:
    steps = [
        ("extract repo", ["bash", "-c", "mkdir -p /repo && tar -xzf /outputs/repo-snapshot-chat-v4b.tar.gz -C /repo"]),
        ("stage checkpoint", ["bash", "-c", "[ -d /workspace/deliberate-v2 ] || cp -r /outputs/deliberate-v2-merged /workspace/deliberate-v2"]),
        (
            "train",
            [
                "bash",
                "-c",
                "cd /repo && PYTHONPATH=/repo python scripts/training/sft.py configs/life_capacity_sft_gptoss_chat_corrective_v4.yaml",
            ],
        ),
    ]
    for name, cmd in steps:
        print(f"== chat-corrective-sft-v4: {name} ==", flush=True)
        subprocess.run(cmd, check=True)
    volume.commit()
    print("== chat-corrective-sft-v4: done ==", flush=True)


@app.local_entrypoint()
def main() -> None:
    train.remote()
