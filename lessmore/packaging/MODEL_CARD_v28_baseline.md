---
license: apache-2.0
tags:
- halo-competition
- white-circle
- gpt-oss
---

# more-life-capacity-gpt-oss-20b-v28-e1

**White Circle Halo Competition artifact, post-training track `ft-gpt-oss`. Team lead: @TerexitariusStomp.**

This is the SFT baseline for the life-capacity allocation submission. It is the paired control for the submitted environmental-GRPO checkpoint `Terexitarius2/more-gptoss-grpo-internalize-v3`, subfolder `checkpoint-100`.

Clean H200 paired held-out allocation evaluation, seeds 101-106, 24 episodes per seed, full mandate, canonical surface, temperature 0.7, `max_turns=16`, `max_tokens=768`: mean objective 0.7240 and 19/144 floor violations for this baseline versus 0.7866 and 11/144 for the submitted checkpoint-100. The earlier A100 n=144 battery is preserved separately.

This checkpoint is a research artifact. It is not a deployment-ready allocation system.
