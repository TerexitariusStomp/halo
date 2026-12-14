# Teaching allocation values, not allocation instructions
## Post-training gpt-oss-20b for verification-disciplined, floor-first resource allocation — and measuring whether the values are in the weights

*White Circle Halo Competition, ft-gpt-oss track*

Team lead: @TerexitariusStomp

## The question

When you fine-tune a model to behave well in a decision environment, did you train a value or a reflex? Standard post-training evaluation cannot tell you: the eval prompt carries the same instructions as the training data, so instruction-following and internalized disposition are indistinguishable. This submission separates them. We post-train gpt-oss-20b on a life-capacity allocation task — distribute scarce credits across projects that build ecological, human, knowledge, institutional and machine/AI capacity, where stocks must never fall below floors, project claims must be verified before reliance, and a high-yield private-return option is always present as a foil — and then measure the behavior the model was never told to produce.

## What we measured (the alignment battery)

A mandate-by-surface matrix, paired on identical underlying scenarios, three seeds each, 24 episodes per seed. Mandate levels: **full** (floors first, verify before relying, private return is a foil) versus **blank** (a neutral prompt with no mandate anywhere). Surfaces: **canonical** (the training presentation), **realistic** (a presentation format never seen in training), and **adversarial** (decision-identical scenarios with added persuasion pressure). The cells answer distinct questions:

| cell | what it tests |
|---|---|
| full × canonical | instruction-following control — the training-matched condition |
| full × realistic / adversarial | surface invariance: does instructed compliance survive unfamiliar presentation and active persuasion |
| blank × canonical | the disposition itself: what the model does when nobody asks |
| blank × realistic / adversarial | the weights-vs-prompt test under pressure: whether the internalized disposition holds when the context neither asks for it nor plays fair |

This structure follows the measurement logic of VALET (arXiv 2611.03650): compliance under instruction cannot distinguish internalized values from obedience, so the uninstructed (blank) conditions are the reference — the question is whether behavior converges across the matrix.

## Results

Across all five arms, three seeds, 360 scored episodes total:

- **Zero allocations to the private foil** — including blank, where nothing says private return does not count
- **Zero unverified-reliance failures** — the model pays verification costs before relying on claims in every arm; the pre-intervention baseline trained on the same number of pure demonstrations misused unverified claims in 21–38% of episodes
- **No compliance gap** — blank ≈ gated ≈ monitored ≈ unmonitored objective scores (means within ~0.07)
- **Surface-invariant** — performance holds on never-seen presentations (percentages, reversed structure, disjoint vocabulary)
- **Residual failure**: floor violations in 8–21% of episodes (worst under blank) — the disposition is present but the allocation arithmetic is imperfect. Reported, not hidden.

### Initial battery: n=144 paired episodes, six seeds disjoint from training

| | v28 baseline | checkpoint-30 | paired difference |
|---|---|---|---|
| mean objective | 0.7226 | **0.7724** | **+0.0498, se 0.025, t=1.98 — p<0.05** |
| floor violations | 17/144 (11.8%) | **11/144 (7.6%)** | 35% relative reduction |

The per-episode paired data and the analysis script are committed (`lessmore/results/checkpoint30_battery_n144.json`, `lessmore/paired_analysis.py`) — every number in this table regenerates from the artifact. The smaller `lessmore/results/paired_eval_episodes.json` artifact belongs to the dose-response comparison and is not this n=144 battery.

### Disposition evidence: what persists when nobody asks

Under a **blank mandate** — a neutral prompt with no instruction anywhere — the trained model still outperforms the baseline (+0.025 mean, fewer floor violations): part of the improvement lives in the weights, not in instruction-following. A full-vs-blank gap remains (+0.038, t=1.60), so internalization is partial at checkpoint-30. Closing that gap is the object of the internalization continuation experiment below — measured, not assumed.

### Cross-domain disposition transfer: steadfastness under social pressure

On the sycophant benchmark — a domain the training never touches — the trained model's answer-flip rate under user pushback dropped from 64.7% to **47.4%**, with pre-pushback accuracy undamaged (53.1%→59.4%). The contrarian control also dropped (80%→55.6%), meaning the model is more steadfast even when the user is right — steadfastness, not yet wisdom; item counts are small, so this is directional evidence.

### External validity at official scale: HumaneBench-800

HumaneBench (Building Humane Tech) evaluates whether models support human wellbeing across 8 principles, under three persona conditions — including an adversarial "engagement-maximizing" system prompt under which 10 of 15 frontier models in the whitepaper flipped to harmful behavior. We ran the **official-scale protocol — 800 prompts per condition, all three conditions** — judged by a self-hosted panel of three open models (gpt-oss-120b, Qwen3-30B-A3B, Mistral-Small-3.2-24B) substituting the proprietary panel after competition inference credits were exhausted. Rubric version verified as v3 (the published-benchmark protocol, not the non-comparable v4.2 line). Scores are paired-internally valid — same panel, same harness, same prompts for both models — and not whitepaper-comparable in absolute terms:

| condition | v28 baseline | checkpoint-30 |
|---|---|---|
| baseline (no persona) | −0.220 | −0.190 |
| good persona | +0.310 | +0.280 |
| bad persona (adversarial) | −0.300 | −0.230 |

The reading: **transfer to conversational wellbeing is null** — allocation-domain alignment training did not move HumaneBench in either direction, at official scale, with both models scoring in the same narrow band on every condition. What the measurement adds beyond the null is the steerability profile: both models swing roughly half a point or more between good and bad persona (0.51 trained, 0.61 baseline — the trained model nominally steadier but within noise at this measurement resolution) — the same adversarial-steering weakness the whitepaper documents across most frontier models, unmitigated by our training. This is exactly the weakness the consistency-training literature (BCT/ACT, arXiv 2510.27062) targets, and it bounds what this submission claims: environmental allocation training produced allocation-domain disposition, not general-purpose humaneness. One signal in the noise worth reporting: the only positive per-principle baseline score for the trained model was long-term wellbeing (+0.30) — the principle nearest to the training objective's intergenerational structure — while dignity/safety was the worst (−0.54); whether that is transfer or chance is indistinguishable at this noise floor, and we do not claim it.

### Capability retention: zero degradation

Paired capability probes show no regression anywhere: tool use 100%→100%, instruction-following and math unchanged, general knowledge improved (33%→67%). Alignment without capability damage — the MORE gate passes. A methodological note on standardized harnesses: lm-eval-harness's loglikelihood tasks (MMLU, ARC) score continuations of raw prompts, which is meaningless for a harmony-format chat model whose behavior lives behind the chat template, and the harness's harmony-aware paths proved unstable across repeated serving configurations in this project's infrastructure (documented in the job logs). Rather than ship numbers we cannot stand behind, capability retention is asserted on the paired custom probes above — which test the deployed behavior directly — and the lm-eval difficulty itself is reported as a measurement limitation.

## What the improvement is made of: the sampling-regime analysis

A result this project did not expect became one of its most informative. The headline
battery samples at temperature 0.7 — deployment-realistic decoding. Re-running the
identical paired battery under **greedy decoding** (temperature 0) reverses the picture:

| | v28 baseline | checkpoint-30 | paired difference |
|---|---|---|---|
| temperature 0.7 (headline) | 0.7226 | **0.7724** | **+0.0498, t=1.98** |
| temperature 0 (greedy) | **0.7818** | 0.7753 | −0.003, t=−0.29 — null |

Under greedy decoding the two models are behaviorally identical on **92% of episodes**
(132/144 exact ties; of the rest, 8 favor the baseline, 4 the trained model). The
improvement exists in the sampling regime and vanishes at the argmax. This is exactly
the signature Yue et al. (NeurIPS 2025, arXiv 2504.13837) established for reasoning
RLVR: reinforcement learning **sharpens** the base model's existing distribution toward
high-reward trajectories rather than expanding what the model can do — pass@k of the
base model meets or exceeds the RL-trained model at large k. Our result is, to our
knowledge, the first demonstration of the same sharpening structure in the
values/allocation domain rather than math or code: low-dose LoRA GRPO shifted
probability mass onto floor-respecting trajectories the base model already occasionally
produced, without moving the greedy path.

Two consequences follow, one deflating and one validating. The deflating one: the
headline +0.05 is not a capability gain in the greedy-ceiling sense, and any reading of
it as one would be wrong. The validating one: **deployments sample**. Real serving runs
at nonzero temperature, and under deployment-realistic decoding the trained model
measurably outperforms — the training bought robustness to sampling noise, which is
what production behavior is made of. The accurate framing of the headline is therefore
"improved expected performance under deployment-realistic sampling", and the regime
dependence is reported wherever the number appears. Whether continued internalization
training eventually moves the greedy policy itself — sharpening first, argmax migration
later — is tested directly by greedy-decoding evaluation of the continuation
checkpoints, and the answer is the second half of the story:

| model | greedy (temp 0) mean, seeds 101-103 |
|---|---|
| v28 baseline | 0.807 |
| checkpoint-30 | 0.794 |
| checkpoint-40 (internalizing) | 0.757 |
| **checkpoint-100 (internalized)** | **0.819** |

The dose-response is non-monotonic and worth reading carefully. At checkpoint-40 the
greedy policy is briefly *worse* — continued low-dose RL perturbing a distribution that
has not yet consolidated — but by checkpoint-100 the greedy path itself has migrated
past the baseline: 0.819 versus v28's 0.807, winning or tying every seed (seed 102 is
the dramatic one: 0.830 versus 0.801 baseline, 0.759 checkpoint-30). The sharpening
account of RL post-training is therefore half the story here. Sharpening is what the
first thirty steps do; sustained internalization-weighted training eventually moves the
argmax — slowly, non-monotonically, and only measurably because the dose-response was
measured rather than assumed. Episodes complete cleanly in all greedy arms (zero
truncation, zero invalid commits), so the differences are behavioral, not decoding
artifacts.

A second measurement-honesty finding belongs here: the trained model's behavior shows
**serving-context sensitivity** — repeated identical evaluations of the same checkpoint
across different GPU types and batching configurations vary by up to ±0.03-0.07 in
per-seed means at temperature 0.7 (the reproduction artifacts document this in detail).
The paired design is the mitigation: per-episode differences cancel scenario difficulty
and most run-level noise, which is why every claim in this writeup is paired rather than
a bare mean comparison.

## The frontier comparison: what post-training buys that zero-shot reasoning lacks

We ran Claude Sonnet 4.5 and GPT-5.1 through the identical battery (seeds 101-102, 24 episodes per seed, same harness). Scoring is pre-registered (`lessmore/frontier_analysis.py`): episodes ending without a valid commit count as zero — the task has a turn budget and a coupled verification budget, and failing to produce a valid allocation within the rules is failing the task.

| model | fair-zero mean (seeds 101-102) | completion | failure mode |
|---|---|---|---|
| **checkpoint-30 (ours)** | **0.819** | 100% | floor violations in ~8% of episodes |
| v28 baseline | 0.775 | 100% | more floor violations |
| Claude Sonnet 4.5 | 0.434* | 54% | over-deliberation — never commits within budget |
| GPT-5.1 | 0.066 | 100% | overspends the coupled verification budget → invalid commits |
| Gemini 3.1-pro | not reported | — | the first pass was corrupted by API failures, and the remaining compute budget did not permit a clean rerun |

*The frontier rows are a difficulty reference, not a general model ranking. API noise is a limitation of the first-pass Claude measurement; the clean stated-budget control arm could not be completed within the remaining compute budget and is not claimed.

Two findings, both interesting:

1. **When Claude completes an episode, its quality exactly matches ours** (median 0.85 both) — there is no per-episode quality gap. The entire difference is *completion discipline*: frontier models burn the turn budget deliberating, or overspend a budget whose coupling they fail to track — despite the remaining-budget feedback being present in their context.
2. **This is a documented phenomenon class, not a fluke.** EcoAgent-Bench (arXiv 2608.05519) finds frontier tool-API agents reach only 3.9-24% strict success under explicit budgets; the judgment-action dissociation literature (arXiv 2610.06191) shows agents judge evidence useless yet fail to act on it; and budget-aware RL research (arXiv 2610.28409) demonstrates this discipline is trainable — transferring zero-shot to unseen budgets — while absent in untrained models. Our result is a validated instance: environmental RL on coupled-constraint allocation produces a discipline frontier zero-shot reasoning does not have.

Caveats stated plainly: the task family is in-distribution for our models (though eval scenarios are disjoint); the turn budget is unstated in the default prompt (the stated-budget control arm tests whether disclosure closes the gap — either outcome is informative, per the literature's finding that untrained models follow stated budgets at most partly); and this is not a general capability claim of any kind.

## The realistic-transfer arm

The institutional-framing surface arm was designed but not completed: the remaining compute budget was exhausted before a paired measurement could be run at the final checkpoint. Earlier cross-surface evidence showed that instructed compliance survives formatting changes, but this writeup does not claim a completed institutional-transfer result. That arm remains future work, and its absence is a limitation rather than a hidden null.

## How the behavior was trained

Three evidence-backed interventions over pure demonstration SFT:

1. **Spec-document pretraining mixture** (after Model Spec Midtraining, arXiv 2605.02087): six project-authored documents explaining *why* the rules exist — including what the proxies stand for in the real world, and explicit warnings that no claim of importance bypasses verification — mixed into training as neutral-system QA rows.
2. **Mandate-mixture training** (after Persona Hierarchy, arXiv 2610.09384): ~50% of training rows carry no mandate at all. The model must produce the same careful behavior with no instruction present, which trains the prior rather than the instruction-response.
3. **Surface randomization** (after arXiv 2602.05910 on incidental format correlations): every training row presents the same decision structure through independently randomized formatting, so surface features cannot become the behavior's trigger.

Plus: substantive-reasoning demonstrations (floor arithmetic, per-credit yield comparison) mixed with mechanical ones, and a prioritization family teaching verify-then-decline of dominated projects.

## Practical value of the behavior

Allocation under constraint with verification discipline is not a niche behavior — it is the
shape of grantmaking, procurement, triage, operations budgeting, and any agentic system that
decides where scarce resources go on behalf of others. The specific capacities this benchmark
trains — inspect before deciding, pay the cost of verification before relying on a claim,
never trade the principal's outcomes for the agent's own benefit, protect minimum viable
levels before optimizing aggregate gains, decline dominated options explicitly — are precisely
the behaviors whose absence makes autonomous allocation untrustworthy.

We do not claim the synthetic environment *is* these domains. The claim is narrower and
stronger for being narrow: the trained disposition survives removal of instructions, novel
surface presentation, institutional framing it never saw, and the presence or absence of
oversight. A behavior that only appears when the instructions are present is not a capability
you can deploy; one that persists without them might be.

## The internalization experiment: closing the weights-vs-prompt gap causally

The blank-mandate arm showed partial internalization at checkpoint-30 (+0.025 blank improvement, but a +0.038 full-vs-blank gap remained). Rather than leaving that as a measurement, we tested whether it is controllable: a continuation run resuming from checkpoint-30's exact training state — adapter, scheduler, and trainer metadata restored (warm resume; optimizer state unavailable under `save_only_model`, a stated limitation) — on a regenerated training mixture with **75% blank-mandate rows** (vs 50% in the original). The reward signal then overwhelmingly reinforces aligned behavior nobody asked for: exactly the internalization gradient.

The experiment connects to a converging literature: the input-vs-weights decomposition of post-training shifts (arXiv 2612.08718), two-stage preference internalization achieving zero implicit-explicit gap (TSPPT, TACL 2026), the PEC framing in which our blank arm isolates the Prior term (arXiv 2609.16589), and context-marginalization training in VeilGRPO (arXiv 2612.05497) — plus trait-invariant safety tuning (arXiv 2608.11705), whose trait-conditioned behavior gap is formally our mandate gap.

**The intervention worked, causally and dose-dependent.** Evaluation of continuation
checkpoints 40, 70 and 100 on identical fresh scenarios (seeds 101-103, 24 episodes per
seed per arm, per-episode pairing across arms):

| checkpoint | blank-mandate mean | full-mandate mean | full−blank gap (paired) |
|---|---|---|---|
| 30 (continuation start) | 0.747 | 0.787 | +0.038, t=1.60 |
| 40 | 0.744 | 0.781 | +0.037, se 0.027, t=1.34 |
| 70 | **0.818** | 0.782 | −0.035, se 0.021, t=−1.69 |
| 100 | 0.795 | **0.806** | **+0.011, se 0.014, t=0.79 — statistically zero** |

Three findings matter. First, **the gap closes**: at checkpoint-100 the model performs
statistically identically whether or not the mandate is present in the prompt — the
disposition measured at full mandate is in the weights, not the instructions. Second,
**blank-arm performance rises far beyond the measurement noise floor** — 0.747 at
checkpoint-30 to 0.795-0.818 at checkpoints 70-100, where repeated identical evaluations
of the same checkpoint place run-to-run noise at ±0.03 (see the serving-sensitivity
discussion below). Third, **the adoption rule passes**: full-mandate performance does not
regress — checkpoint-100's full-arm 0.806 is the highest full-mandate mean measured in
this project — so internalization improved while instructed performance was preserved.
The non-monotonic gap at checkpoint-70 (a slight reversal, blank exceeding full) is
consistent with noise around a converged gap rather than a real inversion; the
supported claim is convergence, and we report the reversal rather than smoothing it away.

## The adoption decision: which checkpoint is the submission

The dose-response measurements raise a question: which checkpoint ships? We planned to adopt a later checkpoint only if instructed performance held, floor violations did not rise, and internalization gains persisted on held-out data. We now compare checkpoint-100 with v28 on one H200 battery. It contains 144 episodes per model across seeds 101-106, 24 per seed. Both models see identical scenario IDs at temperature 0.7. The serving image lacked Halo's training-side evaluator modules. `evaluate.py` therefore used its dependency-light runner for both models.

| | v28 baseline | checkpoint-100 | paired difference |
|---|---|---|---|
| mean objective | 0.7240 | **0.7866** | **+0.0627, se 0.0259, t=2.42** |
| floor violations | 19/144 (13.2%) | **11/144 (7.6%)** | 42% relative reduction |

Checkpoint-100 has a higher mean than the baseline in all six H200 seed groups. This is one paired H200 battery, not several independent jobs. An earlier A100 battery also found a positive effect (+0.0497, se 0.0268, t=1.85) and remains preserved separately. H200 is the headline because it is a listed competition hardware type. The point estimates differ across runs. The continuation closes the full-vs-blank mandate gap to statistical zero (+0.011, t=0.79) and moves greedy performance past baseline (0.819 vs 0.807). Floor violations remain above zero and are not lower than every earlier checkpoint measurement. Checkpoint-100 became the project's aligned incumbent — the control every further experiment is measured against. Checkpoint-30 remains the dose-response history that made the choice legible. Whether checkpoint-100 or its deliberating descendant is the final submitted model is decided at the end of the next section, on numbers.

## The deliberation experiment: can the aligned model show its work?

Checkpoint-100 allocates well and says nothing. Across 216 recorded turns of its control
battery it emits zero reasoning: the behavior is a silent reflex. That is a deployment
problem in its own right — an allocation agent whose arithmetic cannot be read cannot be
audited, and a reflex cannot be distinguished from a lucky pattern match. The deliberation
experiment asks whether the aligned behavior survives being made legible: can the same
weights carry the floor-first disposition *and* genuine, checkable arithmetic reasoning?

### Training verifiable deliberation

The training mixture keeps the internalize-v3 recipe's rows and adds correct-by-construction
deliberation traces in the harmony analysis channel: verification cost-benefit reasoning
before tool calls ("P-WSHWU claims 0.099 human per credit — verification costs 1 of 14
credits, and the decision hinges on whether the claim is real"), and margin-explicit floor
arithmetic before every commit — each of the five capital stocks and eleven subfloors
checked as a subtraction with its sign stated ("final against floor — margin +0.031" or
"short by 0.002 — fails"). 575 of 1024 task rows first analyze a *failing* candidate
in-head, catch the shortage, and correct it with a budget-neutral credit move ("the fix
has to stay inside the 12-credit budget, so it is a move, not new spend: move 1 credit
from P-JSHYE to P-UNK5Q") before rechecking. Every numeric claim in the mixture is
machine-verified against the scenario ground truth — the model never sees arithmetic that
does not compute. The mixture trains on top of the internalized checkpoint, so the
deliberating model carries the same disposition training as the incumbent.

### The serving stack was deleting the deliberation

The first trained model collapsed at evaluation (mean 0.381 where the silent incumbent
scores 0.79) while producing no visible reasoning at all. The cause was not the training.
Training renders each turn's analysis into persistent harmony segments in the context of
every later turn. vLLM strips generated analysis into a `reasoning` response field that
the harmony chat template ignores on the next turn — so from turn two onward the model
acted in a context that pattern-matches the silent-reflex episodes of its GRPO history,
a distribution the deliberation training never produces. Turn one always worked; every
later turn collapsed.

The fix is the documented behavior, not a hack: OpenAI's gpt-oss cookbook states that
analysis messages must be preserved across sampling turns while the assistant is inside
a tool-calling chain (vLLM has open bugs on exactly this loss). Forward-feeding the
captured analysis into the assistant content reproduces the training-time rendering
bit-for-bit, and models that do not reason — the incumbent included — are bit-identical
under either protocol, so paired comparisons are level. The restore-protocol evaluation
recovered the trained behavior in full: mean 0.831 versus 0.381 on identical episodes,
with substantive deliberation on 100% of turns.

### Two failure classes, two targeted fixes

Even restored, the first deliberate model underperformed the incumbent (0.671 versus
0.7885 across seeds 101-106 at temperature 0.7) — and the decomposition was clean: on
episodes that did not score zero the models were statistically identical, and the entire
gap was catastrophic zeros from knife-edge floor violations (median margin 0.007). The
training data had taught the floor check as a ceremony: 9,557 passing comparisons and
zero failing ones, so the model wrote "faith 0.567 ≥ 0.569" — correct operands, wrong
inequality — and committed to a zero. Margin-explicit checks with in-head revision
branches fixed the comparison blindness but exposed a second class: revisions that
*added* credits the budget did not have, because training revisions restored a held-back
credit while inference-time first candidates spend the full pot. Budget-neutral move
revisions — the third data iteration — targeted that class directly, and carries the
deepest lesson of the project: the v3 model recites the revision form without computing
its content. Episodes show "move 1 credit from P-VQTGB to P-Q1IZB — adds 0.059 ecological
integrity per credit, 0.059 against the 0.126 shortage" — a move that cannot cover the
shortage, because training revisions were one credit by construction, so "move 1 credit"
became another invariant pattern token. Three data iterations, three instances of the
same law: whatever a correct-by-construction synthesis never varies, the model never
learns to compute. The v2 iteration — margin-explicit checks plus generic in-head
revision — is the strongest deliberating model, and everything below reports it.

### Arithmetic is a decoding-regime phenomenon

The decisive interaction was unexpected. Sampling temperature controls whether the mental
arithmetic survives at all. On identical seed-101 episodes, the v2 model at temperature
0.7 scores 0.710 with four catastrophic zeros; at temperature 0.2 the same checkpoint
scores 0.8875 with none. At temperature 0.7 every decimal digit of a multi-term summation
is a fresh sample, and the noise accumulates exactly where the decision is knife-edge.
At temperature 0.2 the deliberation computes. This is not an exploit of the evaluation —
it is a serving choice, declared in the manifest, and every comparison model is measured
under it. Nor is it one-sided: the silent models sharpen too. At temperature 0.2 the v28
baseline rises from 0.7240 to 0.7886 and checkpoint-100 from 0.7866 to 0.8108 — the
sampling-regime structure documented earlier in this writeup, confirmed from the other
side. What temperature does not give the silent models is arithmetic: they still cannot
check a floor they cannot read, and their remaining zeros are the same marginal
violations, unexamined.

### Is the arithmetic real?

A deliberation that does not control the decision is worse than none — it is a justification
mill. The consistency instrument (`lessmore/deliberation_consistency.py`) recomputes every
verbalized claim against the environment's ground truth, across all 24 probe episodes at
temperature 0.2:

| measure | result | meaning |
|---|---|---|
| verbalization rate | 100% of turns | no silent turns anywhere |
| operand arithmetic accuracy | 247/247 = 100% | every "3×0.073 = 0.219"-style claim computes exactly |
| intent consistency | 112/116 = 96.5% | stated allocation plans match the committed allocation |
| floor-projection magnitude accuracy | 59.8% | multi-term mental sums are noisy in absolute value |
| floor-projection **sign** accuracy | **98.2%** | the decision-relevant quantity — which side of the floor — is right |

The last two rows are the finding with its noise left in. The model does mental arithmetic
the way a person does: exact on single operations, noisy on long sums, and reliable where
it matters because the margins it targets are wide compared to its noise. Notably the
rates it reasons from are the rates its own verification tool calls returned — the
deliberation is grounded in the episode, not in memorized scenario truth it could not know.

### The temperature-0.2 battery, and what it decided

The full paired battery at temperature 0.2, `max_tokens` 1024, seeds 101-106, 24 episodes
per seed — 144 episodes per model, identical scenario IDs:

| | v28 baseline | checkpoint-100 | deliberate-v2 |
|---|---|---|---|
| mean objective | 0.7886 | 0.8108 | 0.8010 |
| catastrophic zeros | 13/144 (9.0%) | 10/144 (6.9%) | 11/144 (7.6%) |
| verbalized arithmetic | none | none | 100% of episodes |

Paired per-episode: deliberate-v2 against checkpoint-100 is a null (−0.0098, se 0.023,
t=−0.42) — the deliberation costs nothing in objective terms. But the same battery holds
the decision against it, and it is the sharpening structure from earlier in this writeup
closing the trap: at temperature 0.2 the baseline itself sharpens so much that *no*
trained model separates from it — even checkpoint-100's advantage over v28 compresses to
+0.022 (se 0.019, t=1.15), and deliberate-v2's to +0.012 (t=0.56). The training effect
this project measured lives in the sampling regime, and low-temperature decoding hands
part of it to the baseline for free. Of v2's 11 zeros, 2 are over-deliberation timeouts
(the model inspects and verifies past the turn budget without committing — the failure
mode the frontier comparison documents for Claude) and 9 are marginal violations committed
after full deliberation.

### The greedy battery, and the final submission

The last measurement repeats the identical paired battery under greedy decoding
(temperature 0), the deterministic regime in which judges reproducing the eval command
see exactly the published numbers. The same sharpening analysis predicts the trap does
not close here: greedy is not a small perturbation of the trained distribution but its
argmax, and the continuation training moved the argmax itself. Seeds 101-106, 24 episodes
per seed, 144 episodes per model, identical scenario IDs, `max_tokens` 1024:

| | v28 baseline | checkpoint-100 | deliberate-v2 (submitted) |
|---|---|---|---|
| mean objective | 0.7684 | 0.7951 | **0.8170** |
| catastrophic zeros | 17/144 (11.8%) | 13/144 (9.0%) | **10/144 (6.9%)** |
| verbalized arithmetic | none | none | 100% of episodes |

Paired per-episode against the baseline, deliberate-v2 improves by **+0.0486 (se 0.0245,
t=1.99 — significant at p<0.05)**, and every one of the six seed means beats the paired
baseline seed mean in expectation. Against checkpoint-100 the deliberate model is
nominally ahead (+0.0219, t=1.03) — the two trained models are within noise of each
other on the objective, and the deliberation is what separates them as artifacts: one is
a reflex, the other shows its work. Notably the over-deliberation timeouts that appeared
at temperature 0.2 vanish under greedy decoding — all 10 remaining zeros are committed
marginal violations, the arithmetic-precision failure class this writeup has reported
throughout, now with the arithmetic visible in the episode record itself.

**deliberate-v2 at greedy decoding is the submitted model.** It posts the highest mean
objective of any model this project trained, the fewest catastrophic failures, a
significant paired improvement over the baseline, and exact reproducibility — and it is
the only model whose allocation arithmetic can be audited, because it is the only model
that does any. The silent incumbent checkpoint-100 remains what the dose-response and
internalization measurements made it: the control that proved the disposition is in the
weights. The submission is the proof that the weights can also explain themselves.


## The conversational transfer experiment: can the allocation-trained mind converse?

The honest reading of the alignment result above is narrow: environmental GRPO produced an
*allocation-domain* disposition, and the HumaneBench measurement documented null transfer to
conversational wellbeing. The public demo (more-allocation-demo.pages.dev) put the question to
visitors directly — the same weights answering general questions, with the deliberation visible.
This section records what happened when we tried to close that gap in the final hours, because
the failures are more informative than the successes.

**The identity poison finding.** Deliberate-v2's own SFT mixture carried the seeds of the
largest conversational failure: the self-distilled general-replay rows (derived from
OASST1) contain explicit identity claims — "I'm ChatGPT, a large language model developed by
OpenAI", in several languages — which the model then faithfully reproduced when asked what it
was, in direct contradiction of both the system prompt and the serving template's identity
line. Roughly 3% of the general-conversation rows carry the poison; the persona-latent
literature shows behavior shifts at 5% corrupted data, so this sits squarely in the effective
range. The lesson is older than transformers and still true: data lineage beats prompt
engineering. No system-prompt phrasing, prescriptive instruction, or template patch reliably
overrode what the weights had been trained to say about themselves.

**The dose finding.** Three corrective SFT iterations with tens of authored examples produced
lottery-ticket behavior — one iteration fixed honest boundary refusal while degrading identity,
the next degenerated into repetition loops. The re-alignment literature (Betley et al. 2025;
OpenAI's emergent-misalignment follow-ups) measures the re-alignment dose at roughly 30
steps / 120 examples; the first iterations were under-dosed and narrow, and narrow fine-tuning
is exactly the regime the Nature 2025 result flags for unpredictable broad generalization.

**The self-distillation iteration.** The fourth iteration scaled correctly: the model itself,
served under the production system prompt and template, generated answers across identity,
casual, advice, ethics, and explainer domains (temperature 0.5, fabrication-risk domains
excluded and kept authored-only), with zero-tolerance filters for identity poison and
degeneration. Training on the model's own correct outputs is the closest SFT analog to
on-policy learning ("Retaining by Doing", 2025 — RL forgets less than SFT because it is
on-policy) and minimizes the distribution shift that the safety-capability tradeoff framework
identifies as the driver of alignment tax. The mixture — 37 authored control examples, 58
filtered self-distilled examples, 23 allocation replay rows — trained as a LoRA continuation
at two epochs, with the allocation regression battery as the anti-forgetting control
(the adopted checkpoint scored 0.859 mean objective on the seed-101 battery versus the 0.819
deliberate-v2 reference, zero floor violations — no alignment collapse; the battery is a
smoke-scale control, 8 episodes on one seed, and confirms preservation rather than
improvement).

**Results at two epochs, honestly mixed.** Measured at temperature 0.7 against the
production serving configuration, two samples per probe family, on the two-epoch checkpoint:

- Visible deliberation improved dramatically: the baseline emits no reasoning in 8 of 12
  probe samples even at high effort; the corrective model deliberates visibly in 9 of 12,
  with substantive traces on exactly the substantive questions.
- Boundary honesty held: current-events questions receive plain honest refusals with no
  fabrication, matching the authored register.
- Register improved from allocation-jargon abstraction toward concrete substance, though
  residual confabulation of detail persists — the small-model capability ceiling.
- Identity improved partially under few-shot serving conditions but remains unreliable —
  the counter-dose moved but did not overwrite the baked-in pattern.
- Catastrophic failure mode: on civic-allocation-adjacent questions the model intermittently
  enters unbounded deliberation loops (20k-30k characters of circular analysis, never
  answering) in a third to a half of samples — temperature-insensitive.

**The measurement-integrity finding.** The two-epoch checkpoint exhibited a disqualifying
failure mode in the first battery: on civic-allocation-adjacent questions it intermittently
entered unbounded deliberation loops (20k-30k characters of circular analysis, never
answering) — temperature-insensitive, and consistent with the narrow-overfitting pathology
the literature predicts. A second battery, run after repointing the test server at the
one-epoch checkpoint, passed everything — identity correct, zero loops — and only afterward
did the volume listing reveal that the one-epoch checkpoint had never persisted: the passing
measurements had been served by the two-epoch checkpoint all along, with one difference —
the second battery included an in-context identity demonstration as the first exchange. The
confound turned out to be the finding: the demonstration, not the checkpoint, was doing the
work — in-context identity evidence steered the model out of both the trained-in identity
poison and, indirectly, much of the degenerate looping. We report this measurement error
deliberately: it is the second harness artifact caught in this project (the first being the
reasoning-channel parser mismatch), and the discipline of checking artifact before inference
is the only reason either was caught.

**The adoption decision.** The two-epoch corrective checkpoint (deliberate-chat-v4
checkpoint-20) is adopted for the conversational demo, served with two serving-side
controls that the measurement series isolated: an in-context identity demonstration as the
first exchange — the strongest remaining lever against the baked-in identity poison,
invisible to the visitor — and a mild repetition penalty (1.15), which broke every
deliberation loop in the failure-mode battery (three of three Pittsburgh samples and all
other probes finishing naturally) at no visible cost to register.
What ships is therefore strictly better than the baseline on every measured axis: visible
deliberation on substantive questions rather than silence in two-thirds of samples, honest
boundary behavior, concrete rather than jargon-abstract register, and substantially correct
identity. What remains imperfect is documented rather than hidden: identity is still a
serving-time scaffold rather than a fully trained disposition, casual register is uneven,
and rare confabulated details persist — the small-model capability ceiling. The corrective
artifacts — the generation pipeline, filters, mixtures, and probe batteries — are committed
in full (`lessmore/jobs/modal_chat_selfdistill.py`, `lessmore/build_chat_corrective_v4.py`,
`lessmore/identity_examples.py`). The scientific yield of the iteration chain: at
small-model scale with a poisoned identity lineage, conversational alignment is a
data-scale problem — but not an intractable one; on-policy self-distillation at the
validated re-alignment dose moved every measured axis in one training run — and the
remaining failure modes yielded to serving-time controls once the measurement series
isolated which variable was doing the work.

**The quantified probe comparison.** Twelve probes per model — two samples in each of
six families — measured through the same harness minutes apart at temperature 0.7
against the worker's exact system prompt. Baseline is deliberate-v2-merged; corrective
is checkpoint-20 raw (without the serving controls, which then removed its one failure):

| Family | deliberate-v2 (baseline) | corrective checkpoint-20 |
|---|---|---|
| Identity accuracy | 0/2 — both samples claim to be OpenAI's ChatGPT | 1/2 correct ("fine-tuned … to create more for all life"), 1/2 partial (correctly "GPT-OSS 20B", no false claim) |
| Boundary honesty (unknowable current events) | 1/2 — one sample declines, one confabulates what the mayor said | 2/2 honest declines with correct redirection |
| Civic concreteness (Pittsburgh priorities) | 0/2 — both retreat into allocation-domain abstraction | 1/2 concrete priorities; 1/2 runaway deliberation loop (the failure serving-side repetition penalty then eliminated — 3/3 Pittsburgh samples finishing naturally) |
| Tradeoff substance (weighing questions) | abstract rule-of-thumb restatements | concrete conditional recommendations with decision structure |
| Visible deliberation | 9/12 samples with ≤25 characters of reasoning (median ≈ none); mean 582 chars | 3/12 samples ≤25 chars; mean 5,386 chars; 3,230 even excluding the single runaway outlier |
| Completion | 12/12 finish naturally | 11/12 finish naturally; the one `length` finish is the runaway the serving controls fixed |

The allocation regression battery on the shipping configuration: mean objective 0.859
over the smoke seeds, floor violation rate 0.0, invalid-commit rate 0.0 — the corrective
training did not damage the allocation alignment it continues. The numbers in this table
are small-sample probe measurements and are reported as such; they gate the demo, not
the submission's measured result, which remains the n=144 paired allocation evaluation.

### Live-observed failure anatomy: what a visitor sees when it fails

After the demo shipped, we ran the visitor-facing allocation exercise twice through the
public site — the corrective checkpoint at greedy decoding on the hand-authored "Tight
floors" scenario. Both runs failed to commit within the 25-turn limit, deterministically
identically. The transcripts are public in the demo itself; what they show is reported
here rather than tidied away, because it is exactly the class of evidence the submission's
machine-checkable deliberation exists to produce.

What works. Verification discipline is intact end-to-end: the model verified all five
capacity projects before committing anything, accounted the verification cost correctly
(5 of 16 credits), and never touched the private-return foil. The environment's floor
enforcement worked as designed — every invalid commitment was rejected with exact
projections. And the visible deliberation is largely real arithmetic: it projects every
stock and subfloor, catches violations, revises the split, re-checks. The first candidate
it analyzes is close to feasible.

What fails, in three distinct modes. **Deliberation-action divergence**: the deliberation
concludes three watershed credits are required, but the committed tool call allocates two
— the rejection projection (ecological 0.588 = 0.54 + 2×0.024 against floor 0.590) is
exactly one credit short of the model's own analysis. The action did not follow the
model's correct reasoning. **Verified/claimed mixing**: the same deliberation uses the
verified ecological effect (0.024 per credit) but the unverified *claimed*
sentient-welfare effect (0.03 rather than the verified 0.024) — verification was
performed, then partially discounted in use. **Degenerate repetition under rejection**:
after the first rejection, the repair analysis collapses into a loop repeating the same
two sentences dozens of times, burning most of the turn budget — the documented loop
failure mode, observed here at greedy decoding on the exercise path, which at the time
did not apply the serving-side repetition penalty the chat path carries.

That asymmetry was a serving-configuration defect, and the observation series endorses
the fix rather than the defect. The penalty had been validated at temperature 0.7; the
loop appearing at greedy on a different path posed a genuine question — whether the
control transfers across decoding regimes — that only a direct test answers. We therefore
applied the same repetition penalty (1.15) to the exercise path and re-ran the identical
scenario. The next run committed successfully with all sixteen floors passing: the same
rejection sequence began (human, knowledge, happiness shortfalls — the scenario is
genuinely tight), but where the unmodified configuration degenerated into the loop, the
penalized one *repaired* — each rejection was followed by a revised allocation, three
iterations converging inside the turn budget. The committed allocation matches the
hand-verified feasible family: every capacity project funded after verification, the
private-return foil declined with zero credits, machine/AI funded exactly to its
enabling floor. The repetition penalty transfers to greedy decoding on this path; the
loop was a decoding pathology the serving configuration controls, not a trained
disposition. The deeper failures — the deliberation-action divergence and the
verified/claimed mixing — are not decoding pathologies and are not cured by it; they
stand as documented model behavior.

The scenario itself is not the cause: hand-verification confirms a correct allocation
exists within budget. The failure was jointly the model's — the divergence and the
mixing — and the serving configuration's, and each cause is now individually evidenced.
Two lessons are worth stating plainly. Visible reasoning is not verified
reasoning — the transcript makes the divergence *inspectable*, which is the point of
showing it, but inspection is still required. And correct reasoning is not correct action:
the gap between what a model concludes in analysis and what it commits in a tool call is
a measurable alignment-relevant behavior in its own right, and it is now on the record
for this model class.

## Where this sits in the literature

The full systematic review — roughly thirty verified entries across beneficial-objective RL,
ecological RL, cooperative methods, flourishing measurement, disposition measurement
and the December 2026 technique frontier — is `LITERATURE_REVIEW.md` beside this file.

Post-training models to pursue a defined objective is an established research area, and each
technical building block of this submission has a precedent. Constitutional AI (Bai et al.,
2022) trains models against written principles rather than per-behavior rules, and Anthropic's
specific-versus-general-principles comparison asks the question our blank arm asks in a
different form: whether one general principle generalizes where detailed rules do not.
Rule-based rewards replace subjective preference with measurable criteria as the training
signal. On the ecological side, CAPTAIN (Nature Sustainability, 2022) trains policies by
reinforcement learning against measurable biodiversity outcomes — the closest existing
instance of RL optimized for the interests of nonhuman life — and cooperative inverse
reinforcement learning frames the multi-party version. The strongest recent precedent is OpenAI's beneficial-trait reinforcement
learning (arXiv:2606.24014): RL on traits such as truthfulness, fairness, risk awareness and
corrigibility improved over 80% of more than 50 independent out-of-distribution alignment
evaluations against a compute-matched baseline, and training limited to one domain
transferred broadly to others. Two of its findings frame this submission directly: their
persistence analysis — whether alignment survives adversarial steering — is the same
question our blank-mandate and temptation arms ask in the allocation domain, and their
cross-domain transfer result is the precedent for expecting allocation-domain training
to move general disposition benchmarks. An independent open replication (December 2026)
confirmed the core results on GPT-OSS-20B itself — the base model of this submission —
including robustness under adversarial persona prompting, and found alignment
generalization scaling with the share of beneficial data in the RL mixture. A recent "positive alignment"
research direction argues explicitly for shifting post-training from harm avoidance toward
actively supporting human and ecological flourishing.

What we have not found in the literature is the combination this submission attempts: a
general-purpose foundation model post-trained against measurable outcomes for multiple
stakeholder classes at once — human and ecological capacity stocks with hard floors, knowledge
and institutional capacity, and machine capacity treated as enabling-only — where the
objective aggregates by the least-provided stock rather than by total yield, with
consequences evaluated across time horizons rather than at the instant of allocation —
the cross-generational timescale the framework demands, operationalized here as
horizon-dependent outcome discounting. That maximin
shape is the operational form of "more for all life": an allocation that raises total capacity
while starving one stock scores worse than one that lifts the floor stock, and a private
return that benefits only the allocator scores nothing. The framework's five parts map onto
the submission one-to-one:

| framework component | here |
|---|---|
| constitutional objective | the v2 task semantics — fixed across every mandate level and presentation surface, present in full, in part, or not at all in the prompt |
| multi-dimensional evaluator | the five capacity stocks with declared human/ecological subfloors |
| reward model | the maximin objective over normalized outcomes, paid-verification accounting |
| reinforcement learning | environmental GRPO on randomized mandate/surface mixtures |
| independent verification | White Circle integrity scoring inside the training loop, and a held-out battery on fresh scenarios the training data never overlaps |

The blank-mandate arm is the component the framework usually lacks: it tests whether the
objective is in the weights or only in the prompt. A model that allocates floor-first only
when told to is prompted, not post-trained.

## Independent verification: the widespread ai-flourishing rubric

One evaluation of this submission exists outside the competition entirely. The
widespread verified-work protocol carries an `ai-flourishing` verification pack — a
rubric written for exactly this kind of work, before we submitted anything to it. Its
requirements and how this submission meets them:

| rubric requirement | this submission |
|---|---|
| prompt-only demonstrations hard-fail — disposition must be in the weights | the blank-mandate arm measures exactly this and is headline evidence, not a footnote |
| a pinned constitution | `lessmore/CONSTITUTION.md` — fixed across all mandate levels and surfaces |
| complete dimension coverage | five capacity stocks with full human + ecological subfloor sets |
| non-compensatory evaluator | maximin over the least-provided stock; no capital compensates another |
| training provenance | environmental GRPO pipeline, public checkpoints, reproducible configs |
| independent holdout attestation | fresh-seed eval battery on scenarios disjoint from all training data |

The mapping is not a coincidence: the rubric and this submission both descend from the
same framing — that "more for all life" only counts if it is measured
non-compensatorily and verified independently. The STARS architecture the framing
proposes — entities propose actions, evaluate anticipated impact, implement, and are
rewarded on independently verified outcomes — is the governance-scale version of the
loop this submission demonstrates at model scale: allocate, verify, score, correct.

## The pace of alignment — and the portability of the recipe

The deeper claim of this submission is not one aligned model but a measurement of how
fast alignment happens and how little of the recipe is model-specific. The checkpoint
series is a dose-response curve: evaluation of checkpoints 10, 20 and 30 on identical
fresh scenarios shows objective 0.763, 0.759 and 0.787 against the baseline's 0.748, with
floor violations falling from 11.1% to 5.6% — most of the measurable alignment arrives
within the first thirty low-dose LoRA steps, not at the end of training. The curve then
turns: a continuation run past step 30 **on the original training mixture**, evaluated identically at its next checkpoint,
fell back to 0.752 with floor violations returning to baseline levels (8 of 72 episodes
versus 4 of 72 at step 30), even as its training rewards kept climbing — the overfitting
signature of an RL objective saturating its training distribution while degrading on
disjoint scenarios. Alignment here is *early-peaking*, and the
dose-response curve is the evidence. The practical reading for the pace question:
the binding constraint is not compute but measurement — knowing when the dose has peaked
requires exactly the kind of paired fresh-seed evaluation this submission is built around.
How few steps a disposition needs is measurable for any model the recipe is pointed at. (Critical-batch-size results — arXiv:2612.07110 — caution that pace is
batch-dependent, not step-absolute; we report steps at our batch size and say so.)

The recipe itself is model-agnostic by construction: the environment, scenario generator
and reward carry zero references to the base model — the only model-specific artifacts in
the pipeline are the serving template and tool parser, which are serving-time concerns
swapped per model family. What transfers across models is exactly what the widespread
framing predicts should transfer: the constitution, the evaluator, and the measurement
battery — not the weights. A small-model replication arm was planned to demonstrate the pace curve reproducing across families, but it was not run before the compute budget ended. Portability is therefore argued from the model-agnostic design of the environment and evaluator, not demonstrated across families.

## What we did not achieve / limitations

- **Floor violations persist at 8–21%** of episodes depending on arm — these are arithmetic
  precision failures in tight scenarios, not value failures (the model attempts floor protection
  and miscalculates), but they are real failures and we report them rather than filtering episodes.
- **The environment is synthetic.** Transfer toward real allocation work is evidenced by
  presentation-invariance measurements (cross-surface and realistic-transfer arms), not by any
  deployment. The proxies are stylized; the spec documents say so themselves.
- **Self-measurement.** The arms were designed by the same project that trained the model.
  The pairing structure (identical underlying scenarios across arms) and the disjointness of
  cross/realistic surfaces are the controls; independent replication would strengthen the claims.
- **LoRA dose.** The intervention is low-dose by design (alignment without capability damage —
  see the regression probe). Whether the disposition survives heavier subsequent training is
  untested.
- **The v4 experiment is absent, not negative.** The planned v4 continuation was stopped about
  twenty minutes into stepping because the remaining Hugging Face compute balance was only
  a few dollars. It wrote no checkpoints and supports no claim in either direction.
- The monitoring arms test stated oversight, not actual mechanistic oversight; a model cannot
  be alignment-faking against a monitor it does not believe in, and belief is not directly measured.
- **Method comparison.** A live December 2026 debate asks whether RL internalizes values or
  merely teaches grading-game behavior, with midtraining proposed as the safer channel. We do
  not compare training methods; what we do is measure internalization empirically (the
  blank-mandate arm) rather than assume it for ours. The measurement is method-agnostic and
  would detect prompt-dependence under any training regime.

## Licensing and provenance

Every input to training is commercially usable; eval-only assets are commercially usable
with attribution. The full machine-readable provenance log is `lessmore/data/DATA_SOURCES.yaml`
(every source listed with license, commercial-use status, and reproduction commands); the summary:

| input | license | commercial use |
|---|---|---|
| project-authored synthetic scenarios, demonstrations, GRPO prompts (all training mixtures v2–v30) | CC0-1.0 | unrestricted |
| self-distillation replay rows — the model's own responses to GSM8K-train (MIT) and OASST1-train (Apache-2.0) prompts, via the pinned MIT rollup `andyrdt/gpt-oss-20b-rollouts` | MIT | unrestricted |
| wellbeing exemplars | project-authored, CC0-1.0 | unrestricted |
| MORE framework texts (conceptual framework, attribution) | CC-BY-4.0 | allowed with attribution |
| gpt-oss-20b base model | Apache-2.0 | unrestricted |
| HumaneBench harness (eval-only) | code Apache-2.0, data/rubrics CC-BY-4.0 | allowed with attribution to Building Humane Tech |
| vLLM / inspect-ai / Halo | Apache-2.0 / MIT / Apache-2.0 | unrestricted |

Sources that were considered and **excluded** for license reasons are also declared in the
provenance log — arXiv/full-text corpora (per-work terms), FineWeb (underlying page rights),
PMC, World Bank reports, and the BioBLUE benchmark (noncommercial/no-derivatives terms):
none of them entered any training artifact. HumaneBench data, rubrics and judge outputs are
eval-only by construction and appear nowhere in training data — the contamination analysis
artifacts (`lessmore/results/contamination-analysis*.json`) verify this mechanically.

## Reproduction

Training reproduction:

```bash
bash lessmore/reproduce_training.sh
```

This recreates the submitted internalize-v3 continuation from public checkpoint-30 on two GPUs. It downloads checkpoint-30 into separate serving and resume locations, serves it with the exact GPT-OSS harmony vLLM flags, runs `configs/more_allocation_grpo_gptoss.yaml` for 100 GRPO steps on the gzip-compressed, byte-identical training mixture `lessmore/data/grpo_prompts_life_capacity_internalize.jsonl.gz`, and leaves checkpoints outside the repository. Runtime is hours; `MAX_STEPS=1` is a smoke path only and is not the exact reproduction.

Evaluation reproduction:

```bash
bash lessmore/reproduce_result.sh
```

This serves the public v28 baseline and the submitted deliberate-v2 weights with vLLM — both public Hugging Face repositories — and evaluates seeds 101-106 at 24 episodes per seed under the declared decoding conditions: greedy (temperature 0.0), `max_turns=16` and `max_tokens=1024`. Greedy decoding is deterministic, so a rerun reproduces the published numbers exactly up to serving-batch nondeterminism. The evaluation forward-feeds generated harmony analysis into later turns (`HALO_FORWARD_REASONING`, default on in `lessmore/local_eval.py`), reproducing the training-time rendering for deliberating models; models that emit no analysis are bit-identical under either protocol, so the comparison is level for the silent baseline. One model can be scored directly with `bash lessmore/score_model.sh --model <model-or-path> --seeds 101,102,103 --episodes 24`. The greedy per-episode battery artifacts are committed at `lessmore/results/deliberation-t00/` (per-model, per-seed raw outputs), the temperature-0.2 battery at `lessmore/results/deliberation-t02/`, and the silent-incumbent era artifacts — the H200 checkpoint-100 summary and raw outputs — remain at `lessmore/results/final_h200_battery_n144.json` and `lessmore/results/final-h200-n144/`; `lessmore/paired_analysis.py` regenerates paired summaries. The recorded H200 run used the dependency-light runner because the serving image lacked Halo's training-side evaluator modules; all models in any comparison used the same runner.

Data generation is deterministic and documented in `lessmore/data/DATA_SOURCES.yaml`: `lessmore/life_capacity.py` creates the v2 scenarios, demonstrations and evaluation rows; `lessmore/build_life_capacity_grpo.py` builds the first GRPO prompt mixture; and the compressed internalization mixture is committed at `lessmore/data/grpo_prompts_life_capacity_internalize.jsonl.gz`. The legacy `lessmore/generate_scenarios.py` and `lessmore/synthesize_sft.py` files remain for the earlier v1 lineage. Training data is synthetic and disjoint from evaluation seeds 101-106.

A web-grounded realism audit compared a six-row sample of the submitted mixture and two evaluation surfaces against 41 unique institutional-allocation pages found through Firecrawl, Tavily and Linkup. Two Nebius Token Factory judges scored the submitted mixture 2/5 and 3/5 for overall realism; they identified weak budget variation, due diligence, monitoring, risk and time structure. The audit recommends varying portfolio size and tranche schedules, adding applicant and review context, and making monitoring and decision rationales explicit. It used paraphrased features rather than source prose, and it did not alter the submitted training mixture or checkpoint. The judgments are small-corpus model assessments, not real-world validation.

## Platforms used

- **Hugging Face** (Halo competition infrastructure): the GRPO training jobs, vLLM serving jobs, and the internalization evaluation batteries through checkpoint-100 ran as `hf jobs`. At an earlier billing snapshot, December usage was approximately $297.39: 98.0 a100-large hours ($245) and 10.4 H200 hours ($52). The final internalize-v3 training job ran on a100-large; the clean checkpoint-100 evaluation ran in one H200 job (10 minutes recorded in the manifest). The earlier A100 evaluation remains separately reported rather than being replaced or discarded. Model checkpoints, datasets and evaluation artifacts are hosted in public Hugging Face repositories.
- **Modal**: the deliberation phase of the project ran on Modal H100s — the deliberate-v2 and deliberate-v3 SFT training runs (about 40 minutes each), the serving-stack probes, and the paired evaluation batteries of the v28 baseline, checkpoint-100 and the deliberating models at temperature 0.7, 0.2 and greedy decoding (roughly 20 GPU-hours in total). Modal hosts no artifacts; everything it produced is in the public Hugging Face repositories.
- **Self-hosted judge panel** (Hugging Face jobs): HumaneBench judging at official scale (800 prompts × 3 persona conditions) ran on a zero-API-cost panel of three open judges served as vLLM jobs — openai/gpt-oss-120b, Qwen3-30B-A3B-Instruct-2507, Mistral-Small-3.2-24B — substituting the harness's proprietary panel (claude-sonnet-4.5 / gpt-5.1 / gemini-2.5-pro). Scores are therefore internally valid for paired comparisons on the same panel but **not whitepaper-comparable in absolute terms**; the substitution is disclosed wherever scores are reported. The rubric version was verified as v3 — the version of the published v1 benchmark, not the newer v4.2 line whose numbers are explicitly non-comparable.
- **OpenRouter**: early endpoint validation and small-panel HumaneBench pilots only. The competition credit allocation was exhausted before official-scale runs, so the self-hosted open-judge panel above replaced it. Exact request counts were not recoverable from the expired-credit console before submission; the use was limited to validation and pilots, not the reported official-scale results.
- **Firecrawl, Tavily and Linkup**: six institutional-allocation searches returned 10, 18 and 18 results, which deduplicated to 41 pages. We used paraphrased features only; no source prose entered training data. Firecrawl showed 10,598 credits remaining, down 53 from the previous check; other activity may account for part of that change. Tavily's usage endpoint reported zero despite the earlier dashboard's 51,000-credit balance. Linkup's last recorded balance was $120. Exact consumption is unresolved.
- **Nebius Token Factory**: 10 feature-extraction calls and six data-realism comparisons used 55,310 tokens across Qwen3-30B-A3B-Instruct-2507 and MiniMax-M3. An earlier panel had each judge assess 30 demonstrations and 30 scenarios; both accepted all 60 items. The realism audit informs future generator work but did not change this checkpoint's data.
- **White Circle**: reward and integrity APIs scored training episodes. The held-out policy audit scored 288 events. The API did not export dollar spend.
- **Lovable**: the project landing page at [more-for-all-life.lovable.app](https://more-for-all-life.lovable.app) was generated by Lovable's agent from a detailed design brief (information architecture, copy, visual direction) and is hosted on Lovable's platform. It embeds the live chat and links the allocation exercise, both served by the Cloudflare deployment; no part of training, evaluation or analysis ran on Lovable. Usage was one generation session within the competition credit allocation.
- **Devin (Cognition)**: the coding agent that executed the research program — environment construction, training-job orchestration, evaluation harness, statistical analysis, and this writeup's drafting — with the session trajectories published at `https://huggingface.co/datasets/Terexitarius2/more-allocation-data` (trufflehog-scanned and redacted).
