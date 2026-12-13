"""Temporary A/B serving for the corrective-chat continuation, same shape as modal_demo_serve.
scale-to-zero when idle. Exposes vLLM's OpenAI-compatible server through Modal's server
primitive; the Cloudflare worker calls it with the bearer key in the more-alloc-demo secret.

Deploy: modal deploy modal_demo_serve.py
"""
import modal

app = modal.App("more-chat-test")
volume = modal.Volume.from_name("more-deliberate-training", create_if_missing=True)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", add_python="3.12")
    .pip_install("modal==1.7.0")
    .entrypoint([])
    .add_local_file(
        "/home/shredder/Documents/halo-competition/halo-private/jinja-templates/gpt-oss/gpt-oss-harmony-deliberate.jinja",
        "/opt/gpt-oss-harmony.jinja",
    )
)
secret = modal.Secret.from_name("more-alloc-demo")


@app.server(
    image=image,
    gpu="H100",
    volumes={"/outputs": volume},
    secrets=[secret],
    port=8000,
    routing_region="us-east",
    unauthenticated=True,
    target_concurrency=32,
    max_containers=2,
    min_containers=0,
    scaledown_window=900,
    startup_timeout=600,
)
class Server:
    @modal.enter()
    def start(self) -> None:
        import os
        import subprocess
        key = os.environ.get("VLLM_API_KEY", "")
        cmd = [
            "vllm", "serve", "/outputs/deliberate-chat-adapter/checkpoint-12",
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
        ]
        print(*cmd, flush=True)
        self.process = subprocess.Popen(cmd)

    @modal.exit()
    def stop(self) -> None:
        self.process.terminate()
