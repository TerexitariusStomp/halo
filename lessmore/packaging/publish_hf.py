#!/usr/bin/env python3
"""Publish the already-public Hugging Face artifacts for final review.

Run only after the participant explicitly approves publication in the same conversation:

    python lessmore/packaging/publish_hf.py

The script updates existing public repositories. It does not create the public GitHub fork,
post to X, or change repository visibility.
"""
from pathlib import Path
import markdown
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]
api = HfApi()

def upload_text(repo_id, repo_type, path_in_repo, text):
    target = ROOT / ".tmp-publish" / repo_id.replace("/", "_") / path_in_repo
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    api.upload_file(path_or_fileobj=str(target), path_in_repo=path_in_repo, repo_id=repo_id, repo_type=repo_type)
    print("uploaded", repo_type, repo_id, path_in_repo)

# Model cards.
upload_text("Terexitarius2/more-gptoss-grpo-internalize-v3", "model", "README.md", (ROOT/"lessmore/packaging/MODEL_CARD_internalize_v3.md").read_text())
upload_text("Terexitarius2/more-life-capacity-gpt-oss-20b-v28-e1", "model", "README.md", (ROOT/"lessmore/packaging/MODEL_CARD_v28_baseline.md").read_text())

# Dataset card and principal GPT-OSS lineage files.
upload_text("Terexitarius2/more-allocation-data", "dataset", "README.md", (ROOT/"lessmore/packaging/DATASET_CARD.md").read_text())
files = {
    "lessmore/data/life_capacity_v2mix8_sft.jsonl": "gptoss/life_capacity_v2mix8_sft.jsonl",
    "lessmore/data/grpo_prompts_life_capacity.jsonl.gz": "gptoss/grpo_prompts_life_capacity.jsonl",
    "lessmore/data/grpo_prompts_life_capacity_internalize.jsonl.gz": "gptoss/grpo_prompts_life_capacity_internalize.jsonl.gz",
}
for seed in range(101, 107):
    src = Path(f"lessmore/data/life_capacity_eval_seed{seed}.jsonl")
    if (ROOT/src).exists():
        files[str(src)] = f"gptoss/life_capacity_eval_seed{seed}.jsonl"
for src, dst in files.items():
    api.upload_file(path_or_fileobj=str(ROOT/src), path_in_repo=dst, repo_id="Terexitarius2/more-allocation-data", repo_type="dataset")
    print("uploaded dataset", dst)

# Allocation-battery evidence. The raw seed-level outputs mirror the committed evidence directories.
evidence_files = {
    "lessmore/results/final_battery_n144.json": "allocation-n144/final_battery_n144.json",
    "lessmore/results/checkpoint30_battery_n144.json": "allocation-n144/checkpoint30_battery_n144.json",
    "lessmore/results/final_h200_battery_n144.json": "allocation-h200-n144/final_h200_battery_n144.json",
    "lessmore/results/final-h200-n144/provenance.json": "allocation-h200-n144/provenance.json",
    "lessmore/results/final-h200-n144/metadata.txt": "allocation-h200-n144/metadata.txt",
    "lessmore/results/final-h200-n144/reproduce.log": "allocation-h200-n144/reproduce.log",
    "lessmore/results/final-h200-n144/provenance/run_clean_checkpoint.sh":
        "allocation-h200-n144/provenance/run_clean_checkpoint.sh",
}
for side in ("baseline-v28", "internalize-v3-checkpoint-100"):
    for seed in range(101, 107):
        for kind in ("metrics", "results"):
            src = Path(f"lessmore/results/final-n144/{side}/seed-{seed}-{kind}.json")
            evidence_files[str(src)] = f"allocation-n144/{side}/seed-{seed}-{kind}.json"
for side, source_side in (("baseline-v28", "base"), ("internalize-v3-checkpoint-100", "grpo")):
    for seed in range(101, 107):
        for kind, suffix in (("metrics", "json"), ("results", "json"), ("scenarios", "jsonl")):
            src = Path(f"lessmore/results/final-h200-n144/evaluation-output/{source_side}/seed-{seed}/{kind}.{suffix}")
            evidence_files[str(src)] = f"allocation-h200-n144/{side}/seed-{seed}-{kind}.{suffix}"
upload_text("Terexitarius2/halo-eval-artifacts", "dataset", "README.md", (ROOT/"lessmore/packaging/EVAL_ARTIFACTS_CARD.md").read_text())
for src, dst in evidence_files.items():
    api.upload_file(path_or_fileobj=str(ROOT/src), path_in_repo=dst, repo_id="Terexitarius2/halo-eval-artifacts", repo_type="dataset")
    print("uploaded evaluation artifact", dst)

# Static writeup Space: upload Markdown source and a rendered standalone HTML page.
writeup = (ROOT/"lessmore/writeup/WRITEUP_DRAFT.md").read_text()
body = markdown.markdown(writeup, extensions=["tables", "fenced_code"])
page = f"""<!doctype html>
<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
<title>Teaching allocation values, not allocation instructions</title>
<style>
body{{margin:0;background:#f7f8fa;color:#1d2733;font-family:Georgia,serif;line-height:1.65}}main{{max-width:900px;margin:auto;background:white;padding:48px 34px;box-shadow:0 0 0 1px #dfe4ea}}h1,h2,h3{{font-family:-apple-system,Segoe UI,sans-serif;line-height:1.25}}h2{{margin-top:2em;border-top:1px solid #dfe4ea;padding-top:.8em}}table{{border-collapse:collapse;width:100%;font-family:-apple-system,Segoe UI,sans-serif;font-size:.92rem}}td,th{{border:1px solid #d7dde5;padding:6px 8px;text-align:left}}th{{background:#eef2f7}}pre{{background:#101820;color:#e5edf5;padding:1em;overflow-x:auto}}code{{font-family:ui-monospace,SFMono-Regular,monospace}}a{{color:#175cd3}}
</style></head><body><main>{body}</main></body></html>"""
upload_text("Terexitarius2/more-allocation-writeup", "space", "WRITEUP.md", writeup)
upload_text("Terexitarius2/more-allocation-writeup", "space", "index.html", page)
print("done")
