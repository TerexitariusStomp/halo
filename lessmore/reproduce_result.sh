#!/usr/bin/env bash
# Reproduce the headline ft-gpt-oss result end to end: score the v28 baseline and the trained GRPO
# checkpoint-100 on the identical official evaluation (seeds 101-106, 24 episodes per seed = 144 per side)
# and print the paired comparison. Runs on one GPU; all artifacts are public; writes only under /tmp.
# Requires the Halo vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0), with this checkout
# as the working directory.
#
# Expected reference (from the committed final_h200_battery_n144.json artifact):
#   v28-baseline mean objective 0.7240, checkpoint-100 mean objective 0.7866,
#   paired diff +0.0627 (se 0.0259, t=2.42); floor violations 19/144 vs 11/144.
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
CKPT_DIR="${CKPT_DIR:-/tmp/more-ckpt100}"

# checkpoint-100 ships as a subfolder of the training-output repo; fetch it into a plain directory vLLM can serve.
if [ ! -f "$CKPT_DIR/config.json" ]; then
  echo "=== downloading checkpoint-100 weights (subfolder of Terexitarius2/more-gptoss-grpo-internalize-v3) ==="
  "$PYTHON_BIN" - "$CKPT_DIR" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
dest = snapshot_download(
    repo_id="Terexitarius2/more-gptoss-grpo-internalize-v3",
    allow_patterns=["checkpoint-100/*"],
    local_dir="/tmp/more-ckpt100-repo",
)
import os, shutil, sys
src = os.path.join("/tmp/more-ckpt100-repo", "checkpoint-100")
dst = sys.argv[1]
os.makedirs(dst, exist_ok=True)
for name in os.listdir(src):
    s_path = os.path.join(src, name)
    d_path = os.path.join(dst, name)
    if os.path.isdir(s_path):
        shutil.copytree(s_path, d_path, dirs_exist_ok=True)
    else:
        shutil.copy2(s_path, d_path)
print("checkpoint-100 materialized at", dst)
PYEOF
fi

echo "=== base model: Terexitarius2/more-life-capacity-gpt-oss-20b-v28-e1 ==="
bash lessmore/score_model.sh --model Terexitarius2/more-life-capacity-gpt-oss-20b-v28-e1 --outdir "$EVAL_OUT/base" --seeds "$SEEDS" --episodes "$EPISODES"

echo "=== trained model: checkpoint-100 of the internalize-v3 continuation (Terexitarius2/more-gptoss-grpo-internalize-v3) ==="
bash lessmore/score_model.sh --model "$CKPT_DIR" --outdir "$EVAL_OUT/grpo" --seeds "$SEEDS" --episodes "$EPISODES"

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
grpo = load("grpo")
for label, rows in (("v28-baseline", base), ("checkpoint-100", grpo)):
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
    for row in grpo.values()
    for episode in row["per_episode"]
}
common = sorted(base_episodes.keys() & trained_episodes.keys())
if not common:
    raise SystemExit("baseline and checkpoint have no common scenario IDs")
if len(common) != len(base_episodes) or len(common) != len(trained_episodes):
    raise SystemExit("baseline and checkpoint scenario IDs differ")
diffs = [
    trained_episodes[key]["objective"] - base_episodes[key]["objective"]
    for key in common
]
mean_diff = statistics.mean(diffs)
se = statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else 0.0
t_value = mean_diff / se if se else 0.0
print(
    f"checkpoint-100 vs v28-baseline: n={len(common)} "
    f"mean_diff={mean_diff:+.6f} se={se:.6f} t={t_value:.3f}"
)
print("Reference artifact: lessmore/results/final_h200_battery_n144.json")
PYEOF
REPRODUCE_END=$(date +%s)
echo "TIMING phase=reproduce-complete total_seconds=$((REPRODUCE_END - REPRODUCE_START)) unix=$REPRODUCE_END"
