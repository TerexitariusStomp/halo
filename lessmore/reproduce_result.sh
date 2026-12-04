#!/usr/bin/env bash
# Reproduce the headline ft-hf result end to end: score the base model and the trained GRPO model on the
# identical official evaluation (seeds 101/102/103, 24 episodes per seed) and print both mean objectives.
# Runs on one GPU; all artifacts are public; writes only under /tmp. Requires the Halo vLLM image
# (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0), with this checkout as the working directory.
#
# Usage: bash lessmore/reproduce_result.sh
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-$(command -v python || command -v python3 || true)}"
if [ -z "$PYTHON_BIN" ]; then echo "neither python nor python3 is on PATH" >&2; exit 1; fi
REPRODUCE_START=$(date +%s)
echo "TIMING phase=reproduce-start unix=$REPRODUCE_START"

echo "=== base model: Qwen/Qwen3-4B-Instruct-2507 ==="
bash lessmore/score_model.sh --model Qwen/Qwen3-4B-Instruct-2507 --outdir /tmp/more-allocation-eval/base --seeds 101,102,103 --episodes 24

echo "=== trained model: Terexitarius2/more-qwen-grpo-merged ==="
bash lessmore/score_model.sh --model Terexitarius2/more-qwen-grpo-merged --outdir /tmp/more-allocation-eval/grpo --seeds 101,102,103 --episodes 24

echo "=== summary: mean objective over 72 episodes (seeds 101/102/103 x 24) ==="
"$PYTHON_BIN" - <<'PYEOF'
import json
from pathlib import Path

for label in ("base", "grpo"):
    out = Path(f"/tmp/more-allocation-eval/{label}")
    rows = [json.loads((out / f"seed-{seed}" / "metrics.json").read_text()) for seed in (101, 102, 103)]
    objectives = [row["mean_objective_score"] for row in rows]
    print(f"{label}: mean_objective={sum(objectives) / len(objectives):.6f} per-seed={objectives}")
PYEOF
REPRODUCE_END=$(date +%s)
echo "TIMING phase=reproduce-complete total_seconds=$((REPRODUCE_END - REPRODUCE_START)) unix=$REPRODUCE_END"
