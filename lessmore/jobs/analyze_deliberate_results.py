"""Post-eval analysis for the deliberation-restoration experiment.

Pulls the eval battery results from the Modal training volume and produces the decision
table: alignment metrics for the deliberative continuation versus the submitted ckpt-100
and v28 baselines, plus the consistency-instrument scores per seed.

Usage: python lessmore/jobs/analyze_deliberate_results.py
"""
import json
import subprocess
import sys
from pathlib import Path

LOCAL = Path("/tmp/deliberate-eval-results")
VOLUME = "more-deliberate-training"


def sync_results() -> None:
    LOCAL.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        ["modal", "volume", "get", VOLUME, "deliberate-eval/", str(LOCAL), "--force"],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        print("volume get failed:", (r.stderr or r.stdout)[:300])


def main() -> None:
    sync_results()
    seed_dirs = sorted(LOCAL.glob("**/seed-*"))
    if not seed_dirs:
        print("no seed results yet — eval still running")
        sys.exit(1)
    print(f"{'seed':<8} {'objective':>10} {'episodes':>9}")
    for sd in seed_dirs:
        metrics = sd / "metrics.json"
        if metrics.exists():
            m = json.loads(metrics.read_text())
            keys = [k for k in m if "objective" in k.lower() or "score" in k.lower()]
            obj = m.get(keys[0]) if keys else "?"
            print(f"{sd.name:<8} {obj!s:>10} {m.get('episodes_requested', '?'):>9}")
        else:
            print(f"{sd.name:<8} incomplete")
    print("\nbaselines for comparison (final-h200-n144): grpo 0.7866 | v28 0.7240")


if __name__ == "__main__":
    main()
