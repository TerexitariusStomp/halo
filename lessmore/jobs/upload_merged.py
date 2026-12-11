from huggingface_hub import HfApi

api = HfApi()
repo = "Terexitarius2/more-gptoss-deliberate-v1"
api.create_repo(repo, repo_type="model", exist_ok=True, private=True)
api.upload_folder(folder_path="/outputs/deliberate-merged", repo_id=repo, repo_type="model")
print("uploaded to", repo)
