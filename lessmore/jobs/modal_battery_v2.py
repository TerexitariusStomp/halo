"""Full restore-protocol battery for deliberate-v2: seeds 101-106, decision-grade."""
import subprocess

import modal

app = modal.App("more-deliberate-battery-v2")
volume = modal.Volume.from_name("more-deliberate-training", create_if_missing=True)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .pip_install("modal==1.7.0", "huggingface_hub==1.4.1", "openai")
    .entrypoint([])
)
CKPT = "/outputs/deliberate-v2-adapter/checkpoint-257"


@app.function(image=image, gpu="H100", timeout=6 * 3600, volumes={"/outputs": volume})
def run() -> None:
    import os
    # the trainer writes checkpoint-<steps>; resolve the real one
    base = "/outputs/deliberate-v2-adapter"
    ckpt = CKPT
    if not os.path.isdir(ckpt):
        children = sorted(
            (d for d in os.listdir(base) if d.startswith("checkpoint-")),
            key=lambda n: int(n.split("-")[-1]),
        )
        ckpt = os.path.join(base, children[-1])
    steps = [
        ("extract repo", ["bash", "-c", "mkdir -p /repo && tar -xzf /outputs/repo-snapshot-fixed.tar.gz -C /repo"]),
        (
            "battery",
            [
                "bash", "-c",
                f"cd /repo && PYTHONPATH=/repo bash lessmore/score_model.sh --model {ckpt} "
                "--seeds 101,102,103,104,105,106 --episodes 24 --outdir /outputs/v2-battery",
            ],
        ),
    ]
    for name, cmd in steps:
        print(f"== battery-v2: {name} ==", flush=True)
        subprocess.run(cmd, check=True)
    volume.commit()
    print("== battery-v2: done ==", flush=True)


@app.local_entrypoint()
def main() -> None:
    run.remote()
