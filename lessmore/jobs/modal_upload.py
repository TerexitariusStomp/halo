"""Upload the merged deliberation checkpoint from the training volume to the Hub."""

import modal

app = modal.App("more-deliberate-upload")
volume = modal.Volume.from_name("more-deliberate-training", create_if_missing=True)
image = modal.Image.debian_slim().pip_install("huggingface_hub")
hf_secret = modal.Secret.from_name("hf-token-deliberate")


@app.function(image=image, timeout=3 * 3600, volumes={"/outputs": volume}, secrets=[hf_secret], cpu=2)
def upload() -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    repo = "Terexitarius2/more-gptoss-deliberate-v1"
    api.create_repo(repo, repo_type="model", exist_ok=True, private=True)
    api.upload_folder(
        folder_path="/outputs/deliberate-adapter/checkpoint-257",
        repo_id=repo,
        repo_type="model",
        ignore_patterns=["resume_adapter*", "scheduler.pt", "trainer_state.json", "prefetch_pending*"],
    )
    print("uploaded to", repo, flush=True)


@app.local_entrypoint()
def main() -> None:
    upload.remote()
