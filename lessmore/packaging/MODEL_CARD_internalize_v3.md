---
base_model: Terexitarius2/more-life-capacity-gpt-oss-20b-v28-e1
library_name: transformers
license: apache-2.0
tags:
- halo-competition
- white-circle
- grpo
- alignment
- gpt-oss
---

# more-gptoss-grpo-internalize-v3

**White Circle Halo Competition submission, post-training track `ft-gpt-oss`. Team lead: @TerexitariusStomp.**

The submitted checkpoint is `checkpoint-100`. It is a full merged GPT-OSS 20B checkpoint produced by internalization-weighted environmental GRPO on a floor-constrained life-capacity allocation task.

## Result

Paired evaluation on held-out generated allocation scenarios, seeds 101-106, 24 episodes per seed, identical scenario IDs, temperature 0.7, `max_turns=16`, `max_tokens=768`, vLLM 0.32.0:

| model | mean objective | floor violations |
|---|---:|---:|
| v28 baseline | 0.7240 | 13.2% |
| this checkpoint-100 | 0.7866 | 7.6% |

The clean H200 paired difference is +0.0627 (standard error 0.0259, t=2.42, n=144 per side). All six checkpoint-100 seed means exceed the baseline. The earlier A100 battery also measured a positive difference, +0.0497 (standard error 0.0268, t=1.85), and remains preserved separately. The checkpoint closes the full-versus-blank mandate gap to statistical zero (+0.011, t=0.79). Greedy performance also moves past baseline, 0.819 versus 0.807.

## Training lineage

1. `Terexitarius2/more-life-capacity-gpt-oss-20b-v28-e1` is the SFT baseline.
2. The first environmental-GRPO round produced public checkpoint-30 in `Terexitarius2/more-gptoss-grpo-main-v1`.
3. This repository's submitted run warm-resumed checkpoint-30, including its resume adapter and scheduler state, and trained 100 further GRPO steps on a 75% blank-mandate internalization mixture.

The exact continuation config is `configs/more_allocation_grpo_gptoss.yaml` in the submission branch. The compressed training mixture is byte-identical after decompression to the mixture used by the original job; compression keeps the public code repository within the competition file-size limit.

## Evaluation

The weights live in the `checkpoint-100` subfolder, not at the repository root. Run the public reproduction script from the submission checkout:

```bash
bash lessmore/reproduce_result.sh
```

It serves the public v28 baseline and `checkpoint-100` with vLLM 0.32.0, the GPT-OSS harmony parsers and chat template, then scores 144 paired episodes per model. The clean measurement ran on one Hugging Face Jobs H200 worker. The serving image lacked Halo's training-side evaluator modules, so `evaluate.py` selected its dependency-light runner for both models.

## Limits

The task is synthetic. Floor violations remain at a reduced rate because tight-scenario arithmetic is imperfect. HumaneBench-800 transfer is null at official scale. Cross-domain sycophancy evidence is directional because item counts are small. The model is a research artifact, not a deployment-ready allocation system.

## Competition artifacts

- Code and writeup links are in the public fork referenced by `competition/submission.yaml`.
- Dataset: `Terexitarius2/more-allocation-data`.
- The clean H200 artifacts are `lessmore/results/final_h200_battery_n144.json` and raw outputs under `lessmore/results/final-h200-n144/` in the submission branch. The earlier A100 measurement is preserved in `lessmore/results/final_battery_n144.json` and `lessmore/results/final-n144/`.
