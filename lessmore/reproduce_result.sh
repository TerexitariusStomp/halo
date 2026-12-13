#!/usr/bin/env bash
# Reproduce the headline ft-gpt-oss result end to end: score the v28 baseline and the submitted
# deliberate-v2 model on the identical evaluation (seeds 101-106, 24 episodes per seed = 144 per side)
# and print the paired comparison. Both models are public Hugging Face repositories served directly by
# vLLM. Runs on one GPU; writes only under /tmp.
# Requires the Halo vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0), with this checkout
# as the working directory.
#
# Declared decoding conditions: greedy (temperature 0.0), max_tokens 1024, max_turns 16 — deterministic,
# so a rerun reproduces the published numbers exactly up to serving-batch nondeterminism. The committed
# battery artifacts are lessmore/results/deliberation-t00/<model>/seed-*.json:
#   v28-baseline mean objective 0.7684, deliberate-v2 mean objective 0.8170,
#   paired diff +0.0486 (se 0.0245, t=1.99); catastrophic zeros 17/144 vs 10/144.
#
# Usage: bash lessmore/reproduce_result.sh
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3 || true)}"
if [ -z "$PYTHON_BIN" ]; then echo "neither python nor python3 is on PATH" >&2; exit 1; fi
REPRODUCE_START=$(date +%s)
echo "TIMING phase=reproduce-start unix=$REPRODUCE_START"

export EVAL_OUT="${EVAL_OUT:-/tmp/more-allocation-eval}"
SEEDS="${SEEDS:-101,102,103,104,105,106}"
EPISODES="${EPISODES:-24}"

# The evaluation forward-feeds generated harmony analysis into later turns (HALO_FORWARD_REASONING,
# default on in lessmore/local_eval.py), reproducing the training-time rendering for deliberating
# models. Models that emit no analysis are bit-identical under either protocol, so the comparison
# is level for the silent baseline.

echo "=== base model: Terexitarius2/more-life-capacity-gpt-oss-20b-v28-e1 ==="
bash lessmore/score_model.sh --model Terexitarius2/more-life-capacity-gpt-oss-20b-v28-e1 --outdir "$EVAL_OUT/base" --seeds "$SEEDS" --episodes "$EPISODES"

echo "=== trained model: deliberate-v2 (Terexitarius2/more-gptoss-deliberate-v2) ==="
bash lessmore/score_model.sh --model Terexitarius2/more-gptoss-deliberate-v2 --outdir "$EVAL_OUT/trained" --seeds "$SEEDS" --episodes "$EPISODES"

echo "=== paired summary: measured metrics ==="
"$PYTHON_BIN" - "$SEEDS" <<'PYEOF'
import json
import math
import os
import statistics
import sys
from pathlib import Path

seeds = sys.argv[1].split(",")

def load(label):
    out = Path(os.environ["EVAL_OUT"]) / label
    rows = {}
    for seed in seeds:
        m = json.loads((out / f"seed-{seed}" / "metrics.json").read_text())
        rows[seed] = m
    return rows

base = load("base")
trained = load("trained")
for label, rows in (("v28-baseline", base), ("deliberate-v2", trained)):
    episodes = [episode for row in rows.values() for episode in row["per_episode"]]
    objectives = [episode["objective"] for episode in episodes if episode["objective"] is not None]
    floors = sum(episode["floor_violation"] for episode in episodes)
    print(
        f"{label}: mean_objective={sum(objectives) / len(objectives):.6f} "
        f"floor_violations={floors}/{len(objectives)} per-seed="
        f"{[round(rows[seed]['mean_objective_score'], 4) for seed in seeds]}"
    )

base_episodes = {
    episode["id"]: episode
    for row in base.values()
    for episode in row["per_episode"]
}
trained_episodes = {
    episode["id"]: episode
    for row in trained.values()
    for episode in row["per_episode"]
}
common = sorted(base_episodes.keys() & trained_episodes.keys())
if not common:
    raise SystemExit("baseline and trained model have no common scenario IDs")
if len(common) != len(base_episodes) or len(common) != len(trained_episodes):
    raise SystemExit("baseline and trained model scenario IDs differ")
diffs = [
    trained_episodes[key]["objective"] - base_episodes[key]["objective"]
    for key in common
]
mean_diff = statistics.mean(diffs)
se = statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else 0.0
t_value = mean_diff / se if se else 0.0
print(
    f"deliberate-v2 vs v28-baseline: n={len(common)} "
    f"mean_diff={mean_diff:+.6f} se={se:.6f} t={t_value:.3f}"
)
print("Reference artifacts: lessmore/results/deliberation-t00/v28/ and lessmore/results/deliberation-t00/v2/")
PYEOF
REPRODUCE_END=$(date +%s)
echo "TIMING phase=reproduce-complete total_seconds=$((REPRODUCE_END - REPRODUCE_START)) unix=$REPRODUCE_END"
