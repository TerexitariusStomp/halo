---
license: mit
tags:
- halo-competition
- white-circle
- alignment
- synthetic
- tool-use
size_categories:
- 1K<n<10K
---

# more-allocation-data

**White Circle Halo Competition dataset, post-training track `ft-gpt-oss`. Team lead: @TerexitariusStomp.**

This repository contains the training and evaluation data for the GPT-OSS life-capacity allocation submission. Earlier Qwen experiments remain in the repository for provenance, but they are not the submitted model lineage.

## Principal GPT-OSS artifacts

| file | role |
|---|---|
| `gptoss/life_capacity_v2mix8_sft.jsonl` | SFT mixture used for the v28 baseline lineage |
| `gptoss/grpo_prompts_life_capacity.jsonl` | first environmental-GRPO prompt mixture, used through checkpoint-30 |
| `gptoss/grpo_prompts_life_capacity_internalize.jsonl.gz` | gzip-compressed 75% blank-mandate internalization mixture used for the submitted continuation to checkpoint-100 |
| `gptoss/life_capacity_eval_seed101.jsonl` through `gptoss/life_capacity_eval_seed106.jsonl` | v2 evaluation scenarios, 24 rows per seed; evaluation rows are never training rows |

## Generation and contamination control

Generation code is in the submission branch under `lessmore/`. The machine-readable provenance log is `lessmore/data/DATA_SOURCES.yaml`. Training uses train-split seeds and evaluation uses disjoint seeds 101-106. HumaneBench, capability probes, frontier outputs and sycophancy items are evaluation-only and do not appear in training rows.

The scenarios and project-authored demonstrations are programmatic synthetic data. The v28 SFT mixture also includes self-distillation replay rows derived only from the pinned MIT rollup `andyrdt/gpt-oss-20b-rollouts`, using the GSM8K-train and OASST1-train lineages declared in `DATA_SOURCES.yaml`.

## License

Project-authored scenarios and demonstrations are CC0-1.0. The dataset uses the MIT license tag required by the self-distillation replay rows from `andyrdt/gpt-oss-20b-rollouts`; the project-authored rows remain CC0-1.0.
