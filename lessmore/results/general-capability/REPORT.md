# General-capability regression spot check

Measured on HuggingFace Jobs `h200` with `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, vLLM 0.32.0, Hermes tool parser, temperature 0, seed 17 request metadata, max_tokens 320. Job IDs: base `6b125616eac0109646ad5c67` (140 s), GRPO `6b1256169a452457e186cde9` (118 s). Two earlier jobs (`6b1247079a452457e186ba7a`, `6b1247079a452457e186ba7c`) failed before serving because the script path did not put the repository root on `PYTHONPATH`; commit `d98672ec` fixed that invocation.

## Verdict

**No measured general-capability regression.** The base model and the GRPO model both passed **24/24** deterministic spot-check items (pass rate **1.000**) in every category:

| category | base | GRPO |
|---|---:|---:|
| instruction following | 6/6 | 6/6 |
| math | 6/6 | 6/6 |
| general knowledge | 6/6 | 6/6 |
| calculator tool use | 6/6 | 6/6 |

Raw prompts/responses are preserved in `base/responses.json` and `grpo/responses.json`; serving logs are beside them. This is a small public-in-repo smoke battery, not the organizers' private general check. It covers the four categories the post-training guidance names, but cannot rule out regressions on broader instruction following, knowledge, mathematics or tool use.

Estimated GPU cost at the listed $5/H200-hour: base about $0.194, GRPO about $0.164, plus the two failed 137-138 s launches about $0.38 together.
