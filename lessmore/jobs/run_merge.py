"""Pick the adapter directory the trainer actually wrote and run the streaming merge."""
import subprocess
import sys
from pathlib import Path

root = Path("/outputs/deliberate-adapter")
adapter = root
if not (root / "adapter_model.safetensors").exists():
    children = sorted(root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    if children:
        adapter = children[-1]
print(f"merging from {adapter}", flush=True)
subprocess.run(
    [
        sys.executable,
        "/repo/scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir", str(adapter),
        "--output_dir", "/outputs/deliberate-merged",
        "--streaming",
    ],
    check=True,
    env={**__import__("os").environ, "PYTHONPATH": "/repo"},
)
