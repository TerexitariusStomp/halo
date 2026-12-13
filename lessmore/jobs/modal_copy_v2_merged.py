"""One-off: copy the merged deliberate-v2 weights from the public HF repo into the Modal volume,
so the demo serving container boots without a 40GB download each cold start."""
import subprocess
import modal

app = modal.App("more-copy-v2-merged")
volume = modal.Volume.from_name("more-deliberate-training", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub==1.4.1", "hf_transfer")
)


@app.function(image=image, timeout=3600, volumes={"/outputs": volume}, cpu=4)
def copy() -> None:
    import os
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    print("== downloading Terexitarius2/more-gptoss-deliberate-v2 ==", flush=True)
    subprocess.run(
        [
            "python", "-c",
            "from huggingface_hub import snapshot_download; "
            "p = snapshot_download('Terexitarius2/more-gptoss-deliberate-v2', local_dir='/outputs/deliberate-v2-merged'); "
            "print('done', p)",
        ],
        check=True,
    )
    volume.commit()
    print("== copy complete ==", flush=True)


@app.local_entrypoint()
def main() -> None:
    copy.remote()
