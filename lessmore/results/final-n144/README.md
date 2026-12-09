# Earlier A100 n144 allocation battery

This is the earlier Hugging Face `a100-large` measurement. The clean H200 checkpoint-100 battery is
preserved separately at `../final-h200-n144/`, with its paired summary in `../final_h200_battery_n144.json`.

This directory holds the raw seed-level artifacts for the submitted checkpoint-100 comparison.

| side | Hugging Face job | model |
|---|---|---|
| `baseline-v28` | `6b185c316c85904311524828` (`v28-n144-control`) | `Terexitarius2/more-life-capacity-gpt-oss-20b-v28-e1` |
| `internalize-v3-checkpoint-100` | `6b185bff126924c4c851479c` (`int100-n144`) | `Terexitarius2/more-gptoss-grpo-internalize-v3`, subfolder `checkpoint-100` |

Protocol: seeds 101-106, 24 episodes per seed, full mandate, canonical surface, temperature 0.7, `max_turns=16`, `max_tokens=768`, `max_workers=2`, vLLM 0.32.0 with the GPT-OSS harmony parsers. The jobs ran on Hugging Face `a100-large` workers in image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`.

The recomputed A100 result is baseline mean objective 0.7331597222 with 17 floor violations out of 144, versus checkpoint-100 mean objective 0.7828125 with 12 floor violations out of 144. The episode-paired difference is +0.0496527778, standard error 0.0268101768, t=1.8520123232. Regenerate the summary with:

```bash
python3 lessmore/paired_analysis.py lessmore/results/final_battery_n144.json
```

`provenance/run_battery_mandate.sh` is the job script retrieved from the private job bucket, with terminal progress codes and trailing blank lines normalized. Its closing per-episode printout reports `n=0` because that ad hoc parser looked for reward components in a different results schema; the uploaded `metrics.json` and `results.json` files are complete and are the artifacts used here. The job bucket itself is private, so the public evidence of record is the copy in this directory.

These artifacts remain as the earlier A100 measurement; the H200 battery is the listed-hardware result used by the current manifest.
