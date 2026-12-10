import json
import os
import subprocess
from pathlib import Path

import modal


MODEL_ID = "Terexitarius2/more-gptoss-grpo-internalize-v3"
MODEL_REVISION = "15d4ba0a54df5296264f7d093b7deec7e5d58aa3"
MODEL_SUBFOLDER = "checkpoint-100"
SERVED_MODEL = "more-allocation-gpt-oss-20b"
VLLM_PORT = 8000
MAX_CONTAINERS = int(os.environ.get("HALO_DEMO_MAX_CONTAINERS", "4"))
if not 1 <= MAX_CONTAINERS <= 4:
    raise ValueError("HALO_DEMO_MAX_CONTAINERS must be between 1 and 4.")

HALO_ROOT = Path(__file__).resolve().parents[3]
CHAT_TEMPLATE = HALO_ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"

app = modal.App("more-allocation-gpt-oss")
model_cache = modal.Volume.from_name(
    "more-allocation-model-cache",
    create_if_missing=True,
    version=2,
)
image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .add_local_file(str(CHAT_TEMPLATE), "/opt/halo/gpt-oss-harmony.jinja")
)
model_api_secret = modal.Secret.from_name(
    "more-allocation-model-api",
    required_keys=["MODEL_API_KEY"],
)


@app.function(
    image=image,
    gpu="H100",
    cpu=8,
    memory=32768,
    volumes={"/cache": model_cache},
    secrets=[model_api_secret],
    min_containers=0,
    max_containers=MAX_CONTAINERS,
    scaledown_window=60,
    timeout=30 * 60,
)
@modal.concurrent(max_inputs=8, target_inputs=2)
@modal.web_server(
    VLLM_PORT,
    startup_timeout=20 * 60,
    requires_proxy_auth=True,
)
def serve() -> None:
    from huggingface_hub import snapshot_download

    os.environ.setdefault("HF_HOME", "/cache/huggingface-home")
    repo_dir = Path("/cache/model-repo")
    model_path = repo_dir / MODEL_SUBFOLDER
    snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        allow_patterns=[
            f"{MODEL_SUBFOLDER}/config.json",
            f"{MODEL_SUBFOLDER}/generation_config.json",
            f"{MODEL_SUBFOLDER}/model-*.safetensors",
            f"{MODEL_SUBFOLDER}/model.safetensors.index.json",
            f"{MODEL_SUBFOLDER}/tokenizer.json",
            f"{MODEL_SUBFOLDER}/tokenizer_config.json",
        ],
        local_dir=str(repo_dir),
    )

    index_path = model_path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    missing = sorted(
        name
        for name in set(index["weight_map"].values())
        if not (model_path / name).is_file()
    )
    if missing:
        raise RuntimeError(f"Model cache is missing checkpoint shards: {missing}")
    model_cache.commit()

    command = [
        "vllm",
        "serve",
        str(model_path),
        "--served-model-name",
        SERVED_MODEL,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--dtype",
        "auto",
        "--moe-backend",
        "triton",
        "--max-model-len",
        "16384",
        "--gpu-memory-utilization",
        "0.85",
        "--enable-auto-tool-choice",
        "--tool-parser-plugin",
        "/opt/gpt_oss_text_tool_parser.py",
        "--tool-call-parser",
        "gpt_oss_text",
        "--reasoning-parser-plugin",
        "/opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser",
        "openai_gptoss",
        "--chat-template",
        "/opt/halo/gpt-oss-harmony.jinja",
        "--enable-prefix-caching",
        "--api-key",
        os.environ["MODEL_API_KEY"],
    ]
    subprocess.Popen(command)
