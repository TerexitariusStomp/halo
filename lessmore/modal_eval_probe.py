"""Run the public more_allocation reproduction path on one Modal H200.

This is a validation probe for the submitted eval command, not a training job. It uses the same
``lessmore/reproduce_result.sh`` entry point judges can run, with ``SEEDS`` and ``EPISODES`` overridden for
smoke tests. Model downloads persist in the ``halo-eval-h200`` Modal volume so later validation runs do not
pay the network cost again. No token or secret is required; all models are public.
"""

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VOLUME_NAME = "halo-eval-h200"

# Copy only the files needed by the serving-image dependency-light evaluation path. In particular do not
# copy lessmore/data or lessmore/results; evaluation scenarios are generated in-process.
REPO_FILES = [
    "evaluate.py",
    "lessmore/__init__.py",
    "lessmore/core.py",
    "lessmore/life_capacity.py",
    "lessmore/local_eval.py",
    "lessmore/environment.py",
    "lessmore/reproduce_result.sh",
    "lessmore/score_model.sh",
    "jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
    "docker/vllm/plugins/gpt_oss_text_tool_parser.py",
    "docker/vllm/plugins/gpt_oss_reasoning_parser.py",
]

image = modal.Image.from_registry(IMAGE_TAG)
for relative in REPO_FILES:
    image = image.add_local_file(str(ROOT / relative), f"/workspace/{relative}")

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
app = modal.App("halo-more-allocation-eval")


def tail(path: Path, lines: int = 80) -> str:
    try:
        text = path.read_text(errors="replace").splitlines()
    except OSError as exc:
        return f"<unable to read {path}: {exc}>"
    return "\n".join(text[-lines:])


def copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        raise FileExistsError(f"refusing to overwrite persisted evaluation output: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst)


@app.function(
    image=image,
    gpu="H200",
    cpu=8,
    memory=65536,
    timeout=45 * 60,
    volumes={"/persist": volume},
    env={
        "HF_HOME": "/persist/hf-cache",
        "HF_HUB_ENABLE_HF_TRANSFER": "0",
        "PYTHONPATH": "/workspace",
    },
)
def eval_probe(seeds: str = "101", episodes: int = 2, run_label: str = "smoke") -> dict:
    started = time.time()
    run_id = f"{run_label}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}"
    env = dict(os.environ)
    env.update({"SEEDS": seeds, "EPISODES": str(episodes), "PYTHONPATH": "/workspace"})
    os.makedirs("/persist/hf-cache", exist_ok=True)
    for temporary, persistent in (
        (Path("/tmp/more-ckpt100-repo"), Path("/persist/ckpt100-repo")),
        (Path("/tmp/more-ckpt100"), Path("/persist/ckpt100")),
    ):
        if temporary.is_symlink():
            temporary.unlink()
        elif temporary.exists():
            raise RuntimeError(f"unexpected temporary path already exists: {temporary}")
        persistent.mkdir(parents=True, exist_ok=True)
        temporary.symlink_to(persistent, target_is_directory=True)
    proc = subprocess.run(
        ["bash", "lessmore/reproduce_result.sh"],
        cwd="/workspace",
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=43 * 60,
    )
    local_eval = Path("/tmp/more-allocation-eval")
    persisted = Path("/persist/output") / run_id
    copied = False
    if local_eval.exists():
        copy_tree(local_eval, persisted / "more-allocation-eval")
        copied = True
    (persisted if copied else Path("/persist/output")).mkdir(parents=True, exist_ok=True)
    record = {
        "run_id": run_id,
        "seeds": seeds,
        "episodes_per_seed": episodes,
        "returncode": proc.returncode,
        "elapsed_seconds": round(time.time() - started, 3),
        "persisted": str(persisted) if copied else None,
    }
    record_path = Path("/persist/output") / f"{run_id}-record.json"
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    volume.commit()

    output_tail = "\n".join((proc.stdout or "").splitlines()[-120:])
    vllm_tails = {}
    for path in sorted(local_eval.glob("*/vllm.log")) if local_eval.exists() else []:
        vllm_tails[str(path)] = tail(path, 40)
    return record | {"stdout_tail": output_tail, "vllm_tails": vllm_tails}


@app.local_entrypoint()
def main(seeds: str = "101", episodes: int = 2, run_label: str = "smoke") -> None:
    result = eval_probe.remote(seeds=seeds, episodes=episodes, run_label=run_label)
    print(json.dumps(result, indent=2, sort_keys=True))
