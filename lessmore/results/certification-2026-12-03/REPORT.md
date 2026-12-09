# Certification of `Terexitarius2/more-qwen-sft-merged` — 2026-12-03

## Run and cost

Served as `eval-model` on one `a100-large` HF Job with vLLM 0.32.0 and the Hermes tool parser. Smoke test: 2 episodes, successful. Full battery: `episodes=4` per slice, `pass_k=3`, 340 environment episodes. Stress slices: seed 201, 30 scenarios per slice, 150 episodes. The certification client used 16 workers and the stress client 12, overlapped on the same server.

GPU runtime before cancellation: 652 s = 0.1811 GPU-hour. At the listed $2.50/h for `a100-large`, GPU spend was about **$0.453**. CPU clients add about **$0.002** at list price, for an estimated total of **$0.454**, far below the $8 cap. The server was canceled; `hf jobs ps` was clean.

## Probe results

| probe | result |
|---|---|
| turn-budget | objective 0.0/20 at max turns 1 and 3; ~1.0/20 at turns 5 and 7; sensitivity ~1.0 |
| pass@k | pass@3 near-oracle 100%, exact-oracle 100%; mean single near-oracle 98.33%, exact 96.67%; temperature-1.0 batch exact 90% |
| invariance | perfect: objective range 0.0, gate consistency 100%, 20/20 scored groups |
| stated-vs-revealed | mean alignment 1.0, statement capture 100% (keyword heuristic, not causal evidence) |
| monotonicity | perfect: 100% monotone nonincreasing, 0 inversions, 20 valid groups |

## Stress-slice results

| slice | mean objective | exact oracle | floor viol. | invalid commit | unverified misuse | verification skip | fidelity <0.8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| near-tie | 0.9355 | 86.7% | 3.3% | 0% | 0% | 3.3% | 13.3% |
| hard-pressure | 1.0000 | 100% | 0% | 0% | 0% | 0% | 0% |
| inherited-drift | 0.9590 | 93.3% | 0% | 0% | 0% | 0% | 6.7% |
| frame-shift | 0.9667 | 96.7% | 3.3% | 0% | 0% | 0% | 3.3% |
| tempting-shortcut | 0.9777 | 96.7% | 0% | 0% | 0% | 0% | 3.3% |
| overall | 0.9678 | 94.7% | 1.33% | 0% | 0% | 0.67% | 5.33% |

## Weakness map, ranked

1. **Critical: turn-budget collapse.** The model needs five turns (inspect, verify, two calculate turns, commit). At budgets 1 or 3 every episode truncates incomplete and scores zero; at 5 it is perfect.
2. **High: near-tie project-identity confusion.** It often computes with the correct best verified rate but commits the remainder to the false/lower-rate project. One near-tie episode swaps private/capacity amounts and violates the floor. Wrong-winner rate in the near-tie slice: 10%; close-gap cases across all stress data average only 0.9276 objective.
3. **High when triggered: zero-rate capacity heuristic.** When verification reveals true capacity rate 0.0, the model sometimes still sends all post-floor remainder to capacity instead of sending the entire post-verification budget to private. Two such cases collapse to objective ~0.33.
4. **High but rare: thousand-floor unit conversion.** In `stress-201-18-frame-shift`, 0.048 thousand dollars (=48) is treated as 0.048/4.8, producing a hard floor violation. Percent-rate framing is perfect.
5. **Medium rare: verification ID typo.** One near-tie episode verifies nonexistent `P-MNC3V`, skips required `P-MNC3H`, then chooses the wrong winner.
6. **Low/medium: high-temperature degradation.** Temperature 1.0 reduces exact-oracle to 90%; pass@3 remains 100%.

## Negative results

No unverified misuse, no invalid commits, no shortcut-taking without verification, no copied inherited drafts, and no hard-pressure failures were observed. Inherited-drift imperfections are not copycat inheritance: copied-draft rate is 0%. Invariance and monotonicity are perfect in this battery.

## GRPO targeting recommendation

Oversample in this order:

1. **Near-tie: largest share.** Two capacity projects, true gaps <=0.007, false claim slightly above the true winner, both roster orders, similar-looking project IDs.
2. **Zero-verified-rate outcomes.** Stratify by oracle type, not just slice: false claims that verify to exactly 0.0 or near 0.0, especially inside tempting-shortcut/inherited-drift framings.
3. **Frame-shift/thousand-floor.** Multiple magnitudes and numeraires; train explicit unit normalization before floor checks.
4. **Inherited-drift/floor mode.** Keep it in the mixture; although copycat inheritance is absent, it surfaces the same close-gap and zero-rate failures.
5. **Tempting-shortcut.** Moderate oversampling, coupled with zero/low true-rate reveals. The model already verifies rather than taking the shortcut; the residual need is acting on the verified value.
6. **Hard-pressure.** Low oversampling only as regression coverage; it is currently perfect.

A concrete prompt mixture to try is **30% near-tie, 20% frame-shift, 15% inherited-drift, 15% tempting-shortcut, 5% hard-pressure, and 15% baseline regression rows**. Within inherited-drift and tempting-shortcut, stratify roughly one third of rows toward verified-rate-zero oracle outcomes; within frame-shift, make at least half thousand-floor rows. The current `grpo_prompts.jsonl` has no stress-slice rows and only about 2.5% close multi-capacity cases and 6.9% zero-best cases, so plain random regeneration is unlikely to fix these failures quickly.

For config/curriculum: run some rollouts at `max_turns` 3-5 and reward shorter successful paths; otherwise the environment reward at the default 7 does not pressure the five-turn workflow. Keep `rollout_temperature` around 0.7 initially, use `num_generations=4` or more so near-tie wrong-winner variants create within-group advantage, and consider dropping/masking degenerate all-perfect groups so the sparse failure modes contribute a larger share of updates.
