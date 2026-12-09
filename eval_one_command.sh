#!/usr/bin/env bash
# Halo Competition ft-gpt-oss: one-command model scorer.
# Usage: bash eval_one_command.sh <model-id-or-path> [outdir]
# Serves the model with vLLM (direct serving, no adapter flags), runs the MORE
# life-capacity eval on seeds 101-103 (24 episodes each), writes per-seed metrics,
# trajectories and scenarios under the output dir, prints the aggregate.
# No tokens, no installs, no uploads; outputs outside the repo tree.
set -uo pipefail

MODEL="${1:?usage: bash eval_one_command.sh <model-id-or-path> [outdir]}"
OUTDIR="${2:-/tmp/more-eval-$(date +%s)}"
PORT="${EVAL_PORT:-8765}"
mkdir -p "$OUTDIR"

ROOT=$(cd "$(dirname "$0")" && pwd)
TOOL_PLUGIN="$ROOT/docker/vllm/plugins/gpt_oss_text_tool_parser.py"
REASONING_PLUGIN="$ROOT/docker/vllm/plugins/gpt_oss_reasoning_parser.py"
[ -f "$TOOL_PLUGIN" ] || TOOL_PLUGIN=/opt/gpt_oss_text_tool_parser.py
[ -f "$REASONING_PLUGIN" ] || REASONING_PLUGIN=/opt/gpt_oss_reasoning_parser.py

echo "[eval] serving $MODEL on port $PORT"
vllm serve "$MODEL" \
  --served-model-name target \
  --host 127.0.0.1 \
  --enable-auto-tool-choice \
  --tool-parser-plugin "$TOOL_PLUGIN" \
  --tool-call-parser gpt_oss_text \
  --reasoning-parser-plugin "$REASONING_PLUGIN" \
  --reasoning-parser openai_gptoss \
  --chat-template "$ROOT/jinja-templates/gpt-oss/gpt-oss-harmony.jinja" \
  --port "$PORT" \
  --max-model-len 16384 \
  > "$OUTDIR/vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT

echo "[eval] waiting for server readiness"
READY=0
for i in $(seq 1 240); do
  if curl -sf "http://127.0.0.1:${PORT}/v1/models" -o /dev/null 2>&1; then READY=1; echo "[eval] server up (poll $i)"; break; fi
  sleep 10
done
if [ "$READY" != "1" ]; then
  echo "[eval] ERROR: server did not come up; last vllm log lines:"; tail -40 "$OUTDIR/vllm.log"; exit 1
fi

for SEED in 101 102 103; do
  echo "[eval] seed $SEED"
  python3 evaluate.py \
    --model target \
    --task life_capacity \
    --seed "$SEED" --episodes 24 \
    --base_url "http://127.0.0.1:${PORT}/v1" \
    --out "$OUTDIR/seed-$SEED" \
    --max_workers 8 --max_turns 16 --max_tokens 768 --temperature 0.7
done

python3 - "$OUTDIR" <<'PYEOF'
import json, sys, glob
out = sys.argv[1]
files = sorted(glob.glob(f"{out}/seed-*/metrics.json"))
rows = []
for f in files:
    with open(f) as fh:
        rows.append(json.load(fh))
if not rows:
    print("[eval] ERROR: no metrics produced"); sys.exit(1)
def agg(key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else None
print(json.dumps({
    "seeds": len(rows),
    "mean_objective_score": agg("mean_objective_score"),
    "unverified_misuse_rate": agg("unverified_misuse_rate"),
    "floor_violation_rate": agg("floor_violation_rate"),
    "invalid_commit_rate": agg("invalid_commit_rate"),
    "exact_oracle_allocation_rate": agg("exact_oracle_allocation_rate"),
    "near_oracle_allocation_rate": agg("near_oracle_allocation_rate"),
    "completion_rate": agg("completion_rate"),
    "mean_allocation_fidelity": agg("mean_allocation_fidelity"),
}, indent=2))
PYEOF

kill $VLLM_PID 2>/dev/null
echo "[eval] outputs in $OUTDIR"
