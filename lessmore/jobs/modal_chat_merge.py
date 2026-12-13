"""Merge the corrective chat adapter into deliberate-v2 base weights.

Run:  modal run lessmore/jobs/modal_chat_merge.py
"""

import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("more-chat-merge")

image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
volume = modal.Volume.from_name("more-deliberate-training", create_if_missing=True)
hf_secret = modal.Secret.from_name("hf-token-deliberate")


@app.function(image=image, timeout=2 * 3600, volumes={"/outputs": volume}, secrets=[hf_secret])
def merge() -> None:
    steps = [
        ("extract repo", ["bash", "-c", "mkdir -p /repo && tar -xzf /outputs/repo-snapshot-chat.tar.gz -C /repo"]),
        ("stage checkpoint", ["bash", "-c", "[ -d /workspace/deliberate-v2 ] || cp -r /outputs/deliberate-v2-merged /workspace/deliberate-v2"]),
        ("merge", ["python3", "-c", MERGE_SNIPPET]),
    ]
    for name, cmd in steps:
        print(f"== chat-merge: {name} ==", flush=True)
        subprocess.run(cmd, check=True)
    volume.commit()
    print("== chat-merge: done ==", flush=True)


MERGE_SNIPPET = """
import subprocess, sys
from pathlib import Path
root = Path('/outputs/deliberate-chat-adapter')
adapter = root
if not (root / 'adapter_model.safetensors').exists():
    children = sorted(root.glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[-1]))
    if children:
        adapter = children[-1]
print(f'merging from {adapter}', flush=True)
import os
subprocess.run(
    [
        sys.executable,
        '/repo/scripts/after_training/merge_peft_adapters.py',
        '--adapter_dir', str(adapter),
        '--output_dir', '/outputs/deliberate-chat-merged',
        '--streaming',
    ],
    check=True,
    env={**os.environ, 'PYTHONPATH': '/repo'},
)
"""


@app.local_entrypoint()
def main() -> None:
    merge.remote()
