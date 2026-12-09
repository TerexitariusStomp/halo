# Superseded reproduce-command rehearsal evidence

**This directory is not evidence for the submitted GPT-OSS checkpoint-100 result.** It records an older Qwen3-4B rehearsal from December 4. The submitted GPT-OSS n144 evidence is `lessmore/results/final_battery_n144.json` and `lessmore/results/final-n144/`; the H200 GPT-OSS rehearsals in December job logs measured the older checkpoint-30 and are not clean final checkpoint-100 evidence.

## Original Qwen rehearsal note

Authoritative final rehearsal: Hugging Face Job `6b122da79a452457e1869f0d`, completed successfully on 2026-12-04.
It cloned the private `work` branch at commit `4bc5bee121f30ceb5fe82bd60b9f4f97591b79ad` into a clean `/tmp` checkout
and invoked exactly:

```bash
bash lessmore/reproduce_result.sh
```

Environment: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, HF Jobs flavor `h200` (1x H200), `HF_HOME=/tmp/hf`.
The job received `HF_TOKEN` only because the model repos were still private during rehearsal; at final judging the
repos are public and the command needs no token. A GitHub token was likewise only for cloning the still-private copy.

## Timing

| Phase | Final rehearsal |
|---|---:|
| clone/checkout before command | about 4 s inside a 244 s job |
| base model download + vLLM startup | 120 s |
| base evaluation, 3 x 24 episodes | 10 s |
| base total | 130 s |
| GRPO model download + vLLM startup | 95 s |
| GRPO evaluation, 3 x 24 episodes | 13 s |
| GRPO total | 108 s |
| `bash lessmore/reproduce_result.sh` end to end | **240 s (4.0 min)** |
| 30-minute judge budget remaining | **1,560 s (26.0 min)** |

A first complete rehearsal (`6b122c1b9a452457e1869db8`, one commit earlier in the evaluation compatibility work) took
188 s end to end: base startup 85 s + eval 9 s, GRPO startup 80 s + eval 12 s. The two runs bracket normal download
variance; even the slower final run uses only 13.3% of the judge budget. HF job wall times were 196 s and 249 s
including scheduling/clone/output, respectively.

## Scores from the final rehearsal

- base `Qwen/Qwen3-4B-Instruct-2507`: mean objective **0.320353**; per seed 0.304111, 0.288322, 0.368626
- trained `Terexitarius2/more-qwen-grpo-merged`: mean objective **0.9999999999999082**; per seed about 1.0
- exact-oracle allocation: base 0/72, GRPO 72/72
- floor violations across seeds: base 20.8%-37.5% per seed, GRPO 0%
- invalid commits across seeds: base 12.5%-20.8% per seed, GRPO 0%
- all 72 episodes per model were scored; no generation errors

The base mean is somewhat above the submitted 0.301481 but in the same low band; sampling uses temperature 0.7 and
vLLM continuous batching, so small run-to-run variance is expected. The reproduced gap remains very large
(about 0.68 objective points).

## Fidelity choices and image findings

No episode count was reduced. The three official seeds run concurrently, each with the existing `max_workers=8`, so up
to 24 of the 72 episodes per model are in flight. They are exactly the same generated episodes, tools, turn cap,
sampling settings and scoring rules; concurrency only uses the serving capacity that would otherwise idle.

Local image inspection showed two reproducibility blockers and both were fixed before the rehearsal:

1. the standard Halo training image contains no serving engine (`vllm` and `sglang` are absent), so the reproduction
   correctly requires Halo's published vLLM serving image;
2. that vLLM image has `python3` but no bare `python`, and it intentionally lacks training-side packages (`trl`,
   `datasets`, `ray`, `backoff`, `ddgs`). `score_model.sh` now selects `python`/`python3`, and `evaluate.py` falls
   back to `lessmore/local_eval.py` in the slim serving image. That fallback uses the same prompts, tool schemas,
   tool observations, seven-turn cap, scoring logic and output schema without installing anything. It is transparently
   marked in the logs as the dependency-light runner.

`final-h200-job-6b122da7-redacted.log` is the complete final job log (secret-redacted). The larger first-run log is
kept as `first-h200-job-6b122c1b-redacted.log` for comparison.

## Cost

Measured rehearsal spend attributable to this task: 439 billed H200 seconds across two successful rehearsals and one
2-second failed clone launch, about **$0.61** at the displayed $5/hour rate, plus under $0.01 of CPU probe time. The
$8 cap was not approached.
