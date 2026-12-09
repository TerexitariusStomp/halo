# Submission

## Track

- Track: ft-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Team lead: @TerexitariusStomp
- Branch of the public fork that holds the final code: work-gpt-oss

## What changed and why

Environmental GRPO post-trains GPT-OSS 20B with LoRA on a floor-constrained allocation task. The
GPT-OSS configs use its Harmony template, keep attention sinks live during RL and target attention plus
routed-expert projections. The evaluator serializes oracle tool calls because the serving path emits one
call per assistant turn. The only Halo framework change recognizes gzip-compressed JSONL paths.

## Result

Checkpoint-100 scores 0.7866 against 0.7240 for the baseline. The paired difference is +0.0627
(SE 0.0259, t=2.42), with floor violations in 11/144 versus 19/144 episodes. One H200 job measured
144 paired episodes across seeds 101-106, with 24 episodes per seed and identical scenarios.

The earlier A100 battery also improved (+0.0497). Checkpoint-100 closes the full-versus-blank mandate
gap to statistical zero and moves greedy decoding past baseline (0.819 versus 0.807). Sycophancy probes
show lower capitulation under pushback. HumaneBench transfer is null at official scale; capability probes
show no regression. The writeup records the evaluator substitution and measurement limits.

## How to reproduce

Run the manifest command on one H200 in the Halo vLLM 0.32.0 image. From a clean base checkout it fetches
the evaluation-only files from public branch `work-gpt-oss` into `/tmp`, then runs:

```bash
bash lessmore/reproduce_result.sh
```

The script serves both public models, evaluates seeds 101-106 with 24 episodes each at temperature 0.7,
`max_turns=16` and `max_tokens=768`, then prints the paired summary. Outputs go under `/tmp`.

## What it builds on

This reuses Halo, the Building Humane Tech HumaneBench evaluation harness, and
`andyrdt/gpt-oss-20b-rollouts` rows derived from GSM8K-train and OASST1-train. Both external sources are
evaluation-only or replay data; benchmark evaluation rows are not used for training. Allocation scenarios
are project-authored synthetic data.

## Limits

Training used a100-large; the final paired evaluation used one H200 job. Floor violations persist.
HumaneBench transfer is null, frontier comparisons are task-familiarity bound, and the internalization
evidence is behavioral rather than mechanistic. The H200 image lacked Halo's training evaluator modules,
so the run used the dependency-light evaluator for both models.

## Acknowledgment

- Rules read and accepted by: @TerexitariusStomp, 2026-12-02
