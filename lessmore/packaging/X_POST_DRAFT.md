Draft X post for @TerexitariusStomp to review and post (final numbers, greedy decoding):

---
Can an aligned model show its work? For the White Circle Halo Competition (ft-gpt-oss) I post-trained GPT-OSS 20B with environmental GRPO plus deliberation training on floor-constrained allocation — and it does the arithmetic out loud, in auditable form: verification cost-benefit reasoning, margin-explicit floor checks, in-head revision when its own first candidate fails.

Result: mean objective 0.817 vs 0.768 baseline (n=144 paired per side, greedy decoding, t=1.99), zeros down from 11.8% to 6.9% — with machine-checkable deliberation on 100% of episodes. Every operand multiplication exact; 98.2% correct floor-sign calls.

Two findings along the way: vLLM silently deletes harmony analysis in tool-calling chains (the gpt-oss spec says preserve it — restoring it took evaluation from 0.38 to 0.83), and mental arithmetic is a decoding-regime phenomenon — at temperature 0.7 multi-digit sums drown in sampling noise; greedy decoding computes.

Weights, data, eval harness and trajectories are all public.
Writeup: https://huggingface.co/spaces/Terexitarius2/more-allocation-writeup
---

Shorter alternative:

Aligned allocation agents usually can't show their work. Mine can. GPT-OSS 20B post-trained for the Halo Competition: floor-first allocation with margin-explicit arithmetic verbalized on every turn — 0.817 vs 0.768 baseline (paired, n=144), 100% auditable. Plus: vLLM deletes deliberation in tool chains (against spec), and temperature 0.7 corrupts mental arithmetic while greedy computes. Writeup: https://huggingface.co/spaces/Terexitarius2/more-allocation-writeup
