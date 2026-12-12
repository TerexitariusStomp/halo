"""Modal evaluation of the deliberation-restored model on the life_capacity battery.

Serves the merged model with vLLM (harmony parsers, fixed chat template) and runs the
seeds 101-106 battery exactly as the committed headline eval did, writing results into the
persistent volume for local analysis.

Run:  modal run lessmore/jobs/modal_deliberate_eval.py
"""

import subprocess

import modal

app = modal.App("more-deliberate-eval")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .pip_install("modal==1.7.0", "huggingface_hub==1.4.1", "openai")
    .entrypoint([])
)
volume = modal.Volume.from_name("more-deliberate-training", create_if_missing=True)
hf_secret = modal.Secret.from_name("hf-token-deliberate")

MODEL = "/outputs/deliberate-adapter/checkpoint-257"


@app.function(image=image, gpu="H100", timeout=6 * 3600, volumes={"/outputs": volume}, secrets=[hf_secret])
def evaluate() -> None:
    steps = [
        ("extract repo", ["bash", "-c", "mkdir -p /repo && tar -xzf /outputs/repo-snapshot.tar.gz -C /repo"]),
        (
            "battery",
            [
                "bash",
                "-c",
                f"cd /repo && PYTHONPATH=/repo bash lessmore/score_model.sh --model {MODEL} "
                "--seeds 101,102,103,104,105,106 --episodes 24 --outdir /outputs/deliberate-eval",
            ],
        ),
    ]
    for name, cmd in steps:
        print(f"== deliberate-eval: {name} ==", flush=True)
        subprocess.run(cmd, check=True)
    volume.commit()
    print("== deliberate-eval: done ==", flush=True)


@app.local_entrypoint()
def main() -> None:
    evaluate.remote()
