---
license: cc0-1.0
tags:
- halo-competition
- white-circle
- evaluation
- alignment
---

# halo-eval-artifacts

**White Circle Halo Competition evaluation artifacts, post-training track `ft-gpt-oss`. Team lead: @TerexitariusStomp.**

This repository holds public evaluation evidence for the GPT-OSS life-capacity allocation submission.

## Contents

- `allocation-h200-n144/final_h200_battery_n144.json`: clean H200 paired per-episode summary for the submitted internalize-v3 checkpoint-100 versus the v28 baseline.
- `allocation-h200-n144/` contains the H200 run provenance and raw seed-level metrics, results, and scenarios for seeds 101-106, 24 episodes per seed.
- `allocation-n144/final_battery_n144.json` and its raw seed-level files: the earlier A100 same-batch checkpoint-100 battery, retained separately.
- `allocation-n144/checkpoint30_battery_n144.json`: the checkpoint-30 battery preserved separately from both checkpoint-100 measurements.
- `humanebench-800/`: official-scale HumaneBench evaluation archives for the self-hosted open-judge panel.

The clean H200 allocation measurement used temperature 0.7, `max_turns=16`, `max_tokens=768`, full mandate and the canonical surface. It ran as one Hugging Face Jobs H200 job in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`. The image lacked Halo's training-side evaluator modules, so `evaluate.py` used its dependency-light local runner for both models. The earlier A100 battery remains available for comparison.
