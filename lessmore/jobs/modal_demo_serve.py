"""Persistent demo serving for the More Allocation site: deliberate-v2 on one H100,
scale-to-zero when idle. Exposes vLLM's OpenAI-compatible server through a Modal web
endpoint; the Supabase edge function calls it with the bearer key in MODAL_DEMO_VLLM_KEY.

Deploy: modal deploy modal_demo_serve.py
"""
import subprocess

import modal

app = modal.App("more-alloc-demo")
volume = modal.Volume.from_name("more-deliberate-training", create_if_missing=True)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .pip_install("modal==1.7.0")
    .entrypoint([])
    .add_local_file(
        "/home/shredder/Documents/halo-competition/halo-private/jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
        "/opt/gpt-oss-harmony.jinja",
    )
)
secret = modal.Secret.from_name("more-alloc-demo")


@app.function(
    image=image,
    gpu="H100",
    volumes={"/outputs": volume},
    secrets=[secret],
    min_containers=0,
    scaledown_window=900,
    timeout=24 * 3600,
)
@modal.web_server(8000, startup_timeout=900)
def serve() -> None:
    import os
    key = os.environ.get("VLLM_API_KEY", "")
    subprocess.run(
        [
            "vllm", "serve", "/outputs/deliberate-v2-merged",
            "--served-model-name", "deliberate-v2",
            "--host", "0.0.0.0", "--port", "8000",
            "--dtype", "auto", "--moe-backend", "triton",
            "--max-model-len", "16384",
            "--gpu-memory-utilization", "0.85",
            "--enable-auto-tool-choice",
            "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py",
            "--tool-call-parser", "gpt_oss_text",
            "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
            "--reasoning-parser", "openai_gptoss",
            "--chat-template", "/opt/gpt-oss-harmony.jinja",
            "--enable-prefix-caching",
            "--api-key", key,
        ],
        check=True,
    )
