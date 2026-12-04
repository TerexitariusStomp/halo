# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: nebius, firecrawl, white-circle
- Team lead: @TerexitariusStomp
- Branch of the public fork that holds the final code: work

## What changed and why

We built `more_allocation`, a native-tool-use allocation environment, entirely as additive new files (`lessmore/`, `evaluate.py`, `train_more_allocation.py`, `configs/more_allocation_*.yaml`); no Halo behavior changed. The agent must inspect capacity projects, pay budget to verify claims, calculate a floor-constrained maximin split and commit exactly once, under mandate-pressure prompt variants. We post-trained Qwen3-4B-Instruct-2507 with stock Halo: LoRA SFT on 400 programmatic oracle trajectories, then 400 steps of environmental GRPO on an 1,800-row mixture targeted at the failure slices a certification battery had mapped. Allocation under a hard solvency floor with conflicting pressure is a useful alignment-shaped behavior, and the environment grades it deterministically.

## Result

Mean objective on the official evaluation (seeds 101/102/103, 24 episodes per seed, 72 per model, max_tokens 2048, max_turns 7, vLLM 0.32.0, one GPU; training seed 17; 3 measurement seeds per side): base model 0.3014810438520157, GRPO model 0.9999999999999127, with exact-oracle allocations 1.39% to 100%, floor violations 29.17% to 0% and invalid commits 25.00% to 0%. The intermediate SFT checkpoint scored 0.9928284137647336. Stress suite (150 episodes, seed 201), SFT to GRPO: overall 0.967750 to 0.993111; near-tie 0.935451 to 0.966667; hard-pressure 1.000000 to 0.998889 (small regression, an efficiency artifact with exact-oracle allocations); inherited-drift 0.958958 to 1.000000; frame-shift 0.966667 to 1.000000; tempting-shortcut 0.977673 to 1.000000; stress invalid-commit rate 0% to 0.67% (one residual near-tie overspend).

## How to reproduce

```bash
bash lessmore/reproduce_result.sh
```

One GPU; measured on H200 (the base/SFT numbers were first scored on A100 under the identical protocol). A clean-checkout rehearsal of the exact command finished in 240 seconds including two model downloads and two vLLM startups; `run.minutes` rounds that conservatively to 5. It requires the public Halo vLLM image flavor `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`; needs no token and uploads nothing. In that slim serving image the committed dependency-light runner evaluates the same episodes and contract without installing packages. `bash lessmore/score_model.sh <model>` scores any one model.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

Nothing beyond Halo itself, the base model and the partner services named in the manifest (pending team-lead confirmation).

## Limits

LoRA on one 4B model over a synthetic procedural distribution; the official headroom over SFT was small because SFT was already near ceiling; most GRPO groups were degenerate, so this is a repair of SFT failure modes, not broad new competence; one near-tie arithmetic overspend remains; turn-budget rigidity is untested after GRPO; the White Circle integrity reward never scored during training because of rate limiting; no transfer test to real allocation systems. White Circle semantic floor flags are noisy; the deterministic environment gates are the authoritative measurement.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @TerexitariusStomp, 2026-12-02
