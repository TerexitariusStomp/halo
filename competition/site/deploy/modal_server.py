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
MAX_CONTAINERS = int(os.environ.get("HALO_DEMO_MAX_CONTAINERS", "1"))
if not 1 <= MAX_CONTAINERS <= 4:
    raise ValueError("HALO_DEMO_MAX_CONTAINERS must be between 1 and 4.")

parents = Path(__file__).resolve().parents
candidate_root = parents[3] if len(parents) > 3 else None
local_template = candidate_root / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja" if candidate_root else None
CHAT_TEMPLATE = (
    local_template
    if local_template and local_template.is_file()
    else Path("/opt/halo/gpt-oss-harmony.jinja")
)
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"

GPU_MEM_UTIL = os.environ.get("GPU_MEM_UTIL", "0.85")
MAX_MODEL_LEN = os.environ.get("MAX_MODEL_LEN", "16384")
MODAL_GPU = os.environ.get("MODAL_GPU", "A100-80GB")

app = modal.App(os.environ.get("MODAL_APP_NAME", "more-allocation-gpt-oss"))
image = (
    modal.Image.from_registry(VLLM_IMAGE, add_python="3.12")
    .pip_install("modal==1.7.0", "huggingface_hub==1.4.1")
    .entrypoint([])
    .add_local_file(str(CHAT_TEMPLATE), "/opt/halo/gpt-oss-harmony.jinja")
    .add_local_file(
        str(Path(__file__).resolve().parent / "gpt_oss_text_tool_parser.py"),
        "/opt/halo/gpt_oss_text_tool_parser_streaming.py",
    )
)
model_api_secret = modal.Secret.from_name(
    "more-allocation-model-api-v2",
    required_keys=["MODEL_API_KEY", "HF_TOKEN"],
)
# Persistent checkpoint cache: Modal includes 1 TiB/month of volume storage free,
# so the ~40 GiB checkpoint costs nothing and cold starts skip the 2.5-minute re-download.
model_volume = modal.Volume.from_name("more-allocation-model-cache", create_if_missing=True)


@app.function(
    image=image,
    gpu=MODAL_GPU,
    cpu=8,
    memory=32768,
    secrets=[model_api_secret],
    volumes={"/models": model_volume},
    min_containers=0,
    max_containers=MAX_CONTAINERS,
    # 7-minute cold starts make a short window self-defeating: the GPU scales
    # down before the next visitor arrives and every session re-boots. 5 minutes
    # of idle burn (~$0.22) is cheaper than a lost visitor.
    scaledown_window=300,
    timeout=30 * 60,
)
@modal.concurrent(max_inputs=8, target_inputs=2)
@modal.web_server(
    VLLM_PORT,
    startup_timeout=20 * 60,
    requires_proxy_auth=True,
)
def serve() -> None:
    # Persisted cache: re-download only when the volume is empty.
    from huggingface_hub import snapshot_download

    repo_dir = Path("/models/model-repo")
    model_path = repo_dir / MODEL_SUBFOLDER
    os.environ.setdefault("HF_HOME", "/models/huggingface-home")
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
        token=os.environ["HF_TOKEN"],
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
        MAX_MODEL_LEN,
        "--gpu-memory-utilization",
        GPU_MEM_UTIL,
        "--enable-auto-tool-choice",
        "--tool-parser-plugin",
        "/opt/halo/gpt_oss_text_tool_parser_streaming.py",
        "--tool-call-parser",
        "gpt_oss_text",
        "--reasoning-parser-plugin",
        "/opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser",
        "openai_gptoss",
        "--chat-template",
        "/opt/halo/gpt-oss-harmony.jinja",
        "--enable-prefix-caching",
        # Exposes /chat/completions/render so prompt rendering can be verified
        # against production without shelling into the container. Behind the
        # same proxy auth and API key as inference itself.
        "--enable-scale-out",
        "--api-key",
        os.environ["MODEL_API_KEY"],
    ]
    subprocess.Popen(command)
