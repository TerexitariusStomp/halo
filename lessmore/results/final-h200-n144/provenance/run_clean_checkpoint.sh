#!/usr/bin/env bash
set -Eeuo pipefail
cd /workspace

run_id="clean-checkpoint-h200-$(date -u +%Y%m%dT%H%M%SZ)"
persist="/persist/$run_id"
if [[ -e "$persist" ]]; then
  echo "refusing to overwrite $persist" >&2
  exit 2
fi
mkdir -p "$persist"
cat >"$persist/metadata.txt" <<EOF
run_id=$run_id
commit=b04ff1a1
image=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
flavor=h200
seeds=101,102,103,104,105,106
episodes_per_seed=24
temperature=0.7
max_turns=16
max_tokens=768
command=bash lessmore/reproduce_result.sh
EOF

finish() {
  status=$?
  trap - EXIT
  set +e
  if [[ -d /tmp/more-allocation-eval ]]; then
    cp -a /tmp/more-allocation-eval "$persist/evaluation-output"
  fi
  printf 'wrapper_exit=%s\nfinished_at=%s\n' "$status" "$(date -u +%FT%TZ)" >>"$persist/metadata.txt"
  exit "$status"
}
trap finish EXIT
trap 'exit 143' TERM INT

export HF_HOME=/tmp/hf-home
export PYTHONPATH=/workspace
export SEEDS=101,102,103,104,105,106
export EPISODES=24
bash lessmore/reproduce_result.sh 2>&1 | tee "$persist/reproduce.log"
