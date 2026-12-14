"""Reduced allocation regression smoke for the corrective-chat continuation.

Seeds 101, 8 episodes — a fast regression gate, not the full battery: does the
continued model still allocate, verify, respect floors and decline the foil?

Run:  modal run --detach lessmore/jobs/modal_chat_battery.py
"""
import subprocess

import modal

app = modal.App("more-chat-battery-v4")
volume = modal.Volume.from_name("more-deliberate-training", create_if_missing=True)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .pip_install("modal==1.7.0", "huggingface_hub==1.4.1", "openai")
    .entrypoint([])
)


@app.function(image=image, gpu="H100", timeout=3 * 3600, volumes={"/outputs": volume})
def run() -> None:
    steps = [
        ("extract repo", ["bash", "-c", "mkdir -p /repo && tar -xzf /outputs/repo-snapshot-chat-v4b.tar.gz -C /repo"]),
        (
            "battery",
            [
                "bash", "-c",
                "cd /repo && PYTHONPATH=/repo bash lessmore/score_model.sh "
                "--model /outputs/deliberate-chat-v4-adapter/checkpoint-20 "
                "--seeds 101 --episodes 8 --outdir /outputs/chat-smoke-battery-v4",
            ],
        ),
    ]
    for name, cmd in steps:
        print(f"== chat-battery: {name} ==", flush=True)
        subprocess.run(cmd, check=True)
    volume.commit()
    print("== chat-battery: done ==", flush=True)


@app.local_entrypoint()
def main() -> None:
    run.remote()
