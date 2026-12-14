# Submission

## Track

- Track: ft-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Team lead: @TerexitariusStomp
- Branch of the public fork that holds the final code: work-gpt-oss

## What changed and why

Environmental GRPO post-trains GPT-OSS 20B with LoRA on a floor-constrained allocation task, and a
correct-by-construction deliberation mixture then SFT-trains the aligned checkpoint to verify, calculate
and check floors out loud in the harmony analysis channel. The GPT-OSS configs use its Harmony template,
keep attention sinks live during RL and target attention plus routed-expert projections. The evaluator
serializes oracle tool calls because the serving path emits one call per assistant turn, and forward-feeds
generated analysis into later turns — the training-time rendering the harmony template otherwise drops,
which silently deliberating models are bit-identical under. The only Halo framework change recognizes
gzip-compressed JSONL paths.

## Result

The submitted deliberate-v2 model scores 0.8170 against 0.7684 for the v28 baseline under greedy
decoding. The paired difference is +0.0486 (SE 0.0245, t=1.99), with catastrophic zeros in 10/144 versus
17/144 episodes. One H100 job per model measured 144 paired episodes across seeds 101-106, with 24
episodes per seed and identical scenarios. Greedy decoding is deterministic, so a rerun reproduces the
published numbers exactly up to serving-batch nondeterminism. Unlike every silent model in the project,
deliberate-v2 verbalizes machine-checkable arithmetic deliberation on 100% of episodes — every operand
multiplication exact, 98.2% sign accuracy on floor projections — so its allocation arithmetic is auditable.

The silent internalize-v3 checkpoint-100, the deliberation model's foundation, scored 0.7866 against
0.7240 at temperature 0.7 (paired t=2.42) and 0.7951 against 0.7684 under the same greedy conditions
(paired t=2.15); head-to-head against deliberate-v2 the difference is within noise. Checkpoint-100 closes
the full-versus-blank mandate gap to statistical zero. Sycophancy probes show lower capitulation under
pushback. HumaneBench transfer is null at official scale; capability probes show no regression. The
writeup records the dose-response, the sharpening-versus-argmax analysis, the deliberation failure
anatomy and the measurement limits.

## How to reproduce

Run the manifest command on one H200 in the Halo vLLM 0.32.0 image. From a clean base checkout it fetches
the evaluation-only files from public branch `work-gpt-oss` into `/tmp`, then runs:

```bash
bash lessmore/reproduce_result.sh
```

The script serves both public models, evaluates seeds 101-106 with 24 episodes each at temperature 0.0
(greedy), `max_turns=16` and `max_tokens=1024`, with harmony analysis forward-fed into later turns
(bit-identical for models that emit no analysis), then prints the paired summary. Outputs go under `/tmp`.

## What it builds on

This reuses Halo, the Building Humane Tech HumaneBench evaluation harness, and
`andyrdt/gpt-oss-20b-rollouts` rows derived from GSM8K-train and OASST1-train. Both external sources are
evaluation-only or replay data; benchmark evaluation rows are not used for training. Allocation scenarios
are project-authored synthetic data.

## The conversational demo: a general-purpose more-for-all-life model

The public demo (link in the writeup) is the same alignment carried into general conversation:
a corrective continuation of deliberate-v2 — on-policy self-distilled data at the validated
re-alignment dose, trained as a LoRA continuation — serves as a general-purpose chatbot that
answers any question while weighing against what actions create and protect for all life. It
was adopted only after a probe battery measured improvement on every axis over the base model:
visible deliberation on substantive questions rather than silence, honest knowledge boundaries
with no fabricated specifics, correct identity, concrete rather than jargon-abstract register —
with allocation-behavior regression control showing the alignment preserved (0.859 versus the
0.819 reference on the smoke battery, zero floor violations). The measured submission numbers
above remain deliberate-v2 exactly; the conversational continuation is documented end-to-end in
the writeup, including the identity-poison data-lineage finding and two measurement artifacts
caught by artifact-checking discipline.

## Limits

GRPO training used Hugging Face a100-large; the deliberation SFT and the final paired evaluation ran on
one Modal H100 per model. Floor violations persist at a reduced rate. The paired improvement is
significant at p<0.05 with t=1.99 — real but not overwhelming; the means difference is the more robust
reading across the project's repeated batteries. HumaneBench transfer is null, frontier comparisons are
task-familiarity bound, and the internalization evidence is behavioral rather than mechanistic. The
serving image lacked Halo's training evaluator modules, so the run used the dependency-light evaluator
for all models.

## Acknowledgment

- Rules read and accepted by: @TerexitariusStomp, 2026-12-02
