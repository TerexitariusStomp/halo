"""Post-eval analysis for the deliberation-restoration experiment.

Downloads the eval battery results from the artifacts bucket and produces the decision table:
alignment metrics (objective, violations) for the deliberative continuation versus the
submitted checkpoint-100 and v28 baselines, plus the consistency instrument scores.

Usage: python lessmore/jobs/analyze_deliberate_results.py [results-dir]
"""
import json
import subprocess
import sys
from pathlib import Path

BUCKET_PREFIX = "hf://buckets/Terexitarius2/jobs-artifacts"


def latest_eval_dir(local_root: Path) -> Path | None:
    candidates = sorted(local_root.glob("deliberate-eval-*"))
    return candidates[-1] if candidates else None


def main() -> None:
    local_root = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/deliberate-results")
    local_root.mkdir(parents=True, exist_ok=True)
    if not any(local_root.iterdir()):
        print("syncing results from bucket…")
        subprocess.run(
            ["hf", "buckets", "cp", "-r", f"{BUCKET_PREFIX}/", str(local_root)],
            check=False, capture_output=True,
        )
    eval_dir = latest_eval_dir(local_root)
    if eval_dir is None:
        print("no deliberate-eval-* directory found yet — the eval job may still be running")
        sys.exit(1)
    print("eval dir:", eval_dir)
    for seed_dir in sorted(eval_dir.glob("seed-*")):
        metrics = seed_dir / "metrics.json"
        if metrics.exists():
            data = json.loads(metrics.read_text())
            print(seed_dir.name, json.dumps({k: v for k, v in data.items() if not isinstance(v, (list, dict))}, indent=1)[:400])
        else:
            print(seed_dir.name, "(incomplete — no metrics.json)")


if __name__ == "__main__":
    main()
