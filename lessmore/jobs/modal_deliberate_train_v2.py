"""Modal pipeline v2: margin-explicit deliberation continuation, one H100 function.

Same shape as v1 but the mixture teaches floor-checking as computed subtraction with
in-head revision branches, attacking the marginal-violation zero rate measured in v1.

Run:  modal run --detach lessmore/jobs/modal_deliberate_train_v2.py
"""

import subprocess

import modal

app = modal.App("more-deliberate-sft-v2")

image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
volume = modal.Volume.from_name("more-deliberate-training", create_if_missing=True)
hf_secret = modal.Secret.from_name("hf-token-deliberate")


@app.function(image=image, gpu="H100", timeout=6 * 3600, volumes={"/outputs": volume}, secrets=[hf_secret])
def train() -> None:
    steps = [
        ("extract repo", ["bash", "-c", "mkdir -p /repo && tar -xzf /outputs/repo-snapshot-fixed.tar.gz -C /repo"]),
        ("stage checkpoint", ["bash", "-c", "[ -d /workspace/ckpt100 ] || cp -r /outputs/ckpt100-root/checkpoint-100 /workspace/ckpt100"]),
        (
            "train",
            [
                "bash",
                "-c",
                "cd /repo && PYTHONPATH=/repo python scripts/training/sft.py configs/life_capacity_sft_gptoss_deliberate_v2.yaml",
            ],
        ),
    ]
    for name, cmd in steps:
        print(f"== deliberate-sft-v2: {name} ==", flush=True)
        subprocess.run(cmd, check=True)
    volume.commit()
    print("== deliberate-sft-v2: done ==", flush=True)


@app.local_entrypoint()
def main() -> None:
    train.remote()
