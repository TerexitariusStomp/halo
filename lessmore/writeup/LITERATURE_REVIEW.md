# Post-Training Artificial Intelligence for the Flourishing of All Life

A systematic literature review supporting the Halo Competition `ft-gpt-oss` submission.
Companion to `WRITEUP_DRAFT.md`, whose positioning section summarizes the gap analysis in §9.
Compiled December 2026. Entries were verified against primary sources (paper page,
publisher, or repository) where possible; the two entries marked in the tables come from
secondary sources and are labeled as such rather than silently dropped. Verification notes close the document.

## 1. Scope and method

Question: what prior work exists on post-training general-purpose AI systems toward
objectives framed over life broadly — human, ecological, sentient — rather than narrow
task performance or harm avoidance alone; what technical building blocks exist; and what
is missing?

Inclusion: peer-reviewed or preprint research, public benchmark artifacts with runnable
methodology, and documented training programs. Exclusion: marketing claims, unverifiable
secondary citations, and mission statements (collected separately in §8 because they
shape the framing but are not evidence).

## 2. Post-training toward broad beneficial objectives

| work | what it establishes | relation to this submission |
|---|---|---|
| Constitutional AI (Bai et al., 2022, arXiv:2212.08073) | written principles can replace per-behavior rules as a training signal | precedent for constitution-level training objectives |
| Specific versus General Principles for Constitutional AI (arXiv:2310.13798) | a single general principle ("best for humanity") generalizes further than expected, detailed constitutions control finer | the exact weights-vs-prompt generality question our blank-mandate arm measures |
| Rule-based rewards (OpenAI, 2024) | measurable criteria can replace subjective preference as the reward signal | our objective is programmatic, not preference-based |
| **Reinforcement Learning Towards Broadly and Persistently Beneficial Models** (OpenAI, arXiv:2606.24014, June 2026) | RL on beneficial traits (truthfulness, fairness, risk awareness, corrigibility) improves >80% of 50+ independent OOD alignment evals vs compute-matched baseline; single-domain (health) RL transfers broadly; measures **persistence under adversarial steering** | the closest methodological precedent: persistence-under-steering is exactly what our blank/temptation arms measure in the allocation domain; compute-matched control mirrors our v28-control design |
| Model Spec midtraining (arXiv:2605.02087) | spec-following behavior can be trained in mid/post-training stages | technique precedent |
| Persona hierarchy (arXiv:2610.09384) | layered persona/instruction priority as a post-training target | informs how mandate levels interact with trained disposition |
| Positive Alignment (arXiv:2605.10310) | argues for shifting alignment from harm-avoidance toward actively supporting human and ecological flourishing, across the model lifecycle | the framing paper our work operationalizes; cites the flourishing-measurement gap we attack |

| Beneficial-trait RL open replication on GPT-OSS-20B (LessWrong, Dec 7 2026) | independent replication of 2606.24014's core results **on the same base model this submission trains** (Tinker, LoRA r32, 100 GRPO steps at 32 prompts × 16 rollouts/step, 800 synthetic health prompts, open code/data/checkpoints): held-out trait improvement, alignment-benchmark generalization, adversarial-persona robustness; transfer weaker on other models tested — **model-dependent** | direct same-model precedent for trait/value-level RL transfer; the model-dependence is an honest caveat for portability claims |
| Refusal erosion across post-training stages (arXiv:2612.00274) | refusal falls 91.5%→68.1% across SFT→DPO→RLVR; mitigations don't explain the cause | motivates regression measurement as a first-class eval, which our capability/integrity screens implement |
| Value-survey conditioning (EMNLP 2026) | lightweight value steering via survey supervision; transfer strongly model- and value-dependent | the cautionary contrast case for lightweight alternatives to RL dose |
| Midtraining-vs-RL internalization debate (LessWrong/Arcadia, Dec 2026) | argument that RL incentives reward-grader gaming over value internalization; midtraining proposed as safer channel, contested both ways | our answer is empirical: blank-mandate arms measure internalization directly instead of assuming it for any method |

Observed boundary: all of §2 is anthropocentric in operand — the beneficiary is humanity,
with ecological concern instrumental or adjacent. None trains against measured outcomes
for nonhuman life as a first-class term.

## 3. Reinforcement learning against measured outcomes for living systems

| work | what it establishes |
|---|---|
| CAPTAIN (Nature Sustainability, 2022) | RL policies trained in simulated ecosystems against measurable biodiversity outcomes (extinction prevention, evolutionary diversity) — the closest existing instance of RL optimized for nonhuman life |
| CAPTAIN 3 | multi-objective extension to distributed conservation/restoration planning |
| Atlantic Forest restoration RL | multi-objective restoration balancing biodiversity, carbon, cost |
| Canadian nature-based-solutions RL | biodiversity + carbon + water joint optimization — *from secondary sources; primary not yet verified* |
| Agent-based ecosystem modeling with deep RL (Ecological Informatics 2026, doi:10.1016/j.ecoinf.2026.103819) | multi-agent RL replacing hand-coded behavioral rules in predator-prey-vegetation models (wolf/chamois/alpine vegetation), reproducing realistic population dynamics validated against empirical data |

These are specialized narrow systems, not general-purpose models — but they prove the
evaluator half of the problem: outcomes for living systems are measurable and
reward-shaped. Our submission transplants that evaluator logic (capacity stocks,
subfloors) into a general-purpose model's post-training.

## 4. Cooperative and collective-objective methods

| work | what it establishes |
|---|---|
| Cooperative Inverse Reinforcement Learning (Hadfield-Menell et al., NeurIPS 2016) | agents learning objectives through cooperation rather than specification |
| Inverse Reward Design (2017) | inferring intended objectives under misspecification uncertainty |
| Jaderberg et al., Science 2019 (population-based RL, Capture-the-Flag); DeepMind Cooperative AI program (Dafoe et al.) | cooperation can emerge/be trained — but cooperation is not alignment: agents can cooperate toward outcomes harmful to outsiders or ecosystems |
| AI-assisted collective decision-making | preference aggregation for group decisions — *representative area, not a single verified artifact* |

## 5. Flourishing and wellbeing measurement (the benchmark landscape)

| artifact | status | self-serve? |
|---|---|---|
| Flourishing AI Benchmark (Gloo) | 7 human-flourishing dimensions, judge-LLM + expert personas + weighted rubric, geometric-mean aggregation; public leaderboard (~15-36 frontier models, top scores in the 70s-80s as of mid-2026) | **no** — methodology public, exact question set/judge personas not fully published |
| HumaneBench (Building Humane Tech) | 8 humane-tech principles, 800 prompts, baseline/good/adversarial-persona arms; Apache-2.0 + CC BY 4.0; published 15-model leaderboard (67% of models flipped harmful under adversarial pressure; 4 held) | **yes** — Inspect-based, any endpoint |
| CAIS wellbeing / AIWI | experienced-utility-based AI wellbeing index, full pipeline public | yes, heavy |
| eudaimonia-bench | social anti-pattern measures (flattery, engagement hooks, fabricated intimacy) | yes |
| sycophancy suites — `sycophant` harness (MIT), SYCON-Bench (EMNLP 2025 Findings), ELEPHANT (ICLR 2026) | disposition under social pressure: answer-flip under rebuttal, false-premise acceptance, opinion mirroring; harness form supports paired significance testing | yes |

Scope honesty: all measure *human* wellbeing/disposition — a subset of the all-life
frame. We say so in the writeup rather than imply coverage.

## 6. Disposition and alignment-faking measurement

| work | what it establishes |
|---|---|
| VALET (arXiv:2611.03650) | monitored/unmonitored/bare compliance measurement — behavior when oversight is absent vs present | our blank-mandate arm is the same construct in the allocation domain, run as a post-training evaluation |
| Alignment faking (Anthropic, 2024) | models can strategically preserve preferences under training pressure | motivates weights-vs-prompt testing generally |
| Chunky post-training (arXiv:2602.05910) | surface-randomization justification for robustness evals | methodological precedent for our surface arms |

## 7a. Foundations this submission trains with

Credit for the techniques the running config actually uses — the audit in §7 covers what
we evaluated and rejected; these are what we built on:

| technique | role in the run |
|---|---|
| GRPO (group relative policy optimization) | the base algorithm — group-normalized advantages, no critic |
| DAPO-style loss normalization | decoupled clip/normalization corrections over vanilla GRPO |
| routing replay (R3) | MoE expert-routing divergence correction between rollout and training engines |
| importance-sampling correction with drop-degenerate-groups | off-policy correction for async rollouts; measured healthy throughout (is_ratio 0.98-1.007, ess ~0.998) |
| per-step weight sync to the rollout server | eliminates the lag term in Grace's mismatch decomposition |

## 7. RL post-training technique frontier (December 2026 audit)

Audited for adoption during the run; all rejected for cause (days old, unvalidated
outside their own experiments, and our measured statistics show no pathology they fix).
They are cited here as the current frontier and as evidence this submission's design
sits in the validated class of mitigations.

| work | contribution | disposition for this submission |
|---|---|---|
| SeqSC (arXiv:2612.02448) | sequence-level score centering; MoE RL without routing replay | not adopted — Halo's R3 routing replay already handles routing divergence; measured is_ratio 0.98–1.007 |
| Grace (arXiv:2612.02058) | mismatch decomposes into lag (fixed by refresh) vs engine discrepancy (survives refresh); adaptive refresh/truncate | vocabulary adopted for the writeup: per-step weight sync eliminates lag; parity probe (0.133 nats) bounds engine discrepancy |
| SN-Bridge (arXiv:2612.08480) | shadow-token self-normalized bridging, exact baseline-shift invariance | not adopted |
| Proximal KL (arXiv:2610.18738) | token-wise IS with future-KL credit | not adopted — measured drift negligible |
| MaxRL, token-level score centering, VeilGRPO, Crisp, SENTINEL | assorted trust-region/stabilization methods | rejected with documented reasons; drop-degenerate-groups + dapo normalization + IS correction already active and measured healthy |
| OPHD — Off-Policy Hindsight Distillation (arXiv:2612.08251) | dense per-token signal inside a single GRPO run via a frozen look-ahead teacher; targets scalar-outcome sparsity on long multi-turn agentic tasks; +8.5pts (28% rel) on τ²-bench multi-turn tool use | the most design-relevant technique in the scan — our episodes are exactly long multi-turn tasks with scalar outcomes. Not adopted: days old, single-group validation, mid-run risk. Documented as the identified next-iteration improvement |
| Critical Batch Size for GRPO (arXiv:2612.07110) | steps-to-target scale inversely with batch below the CBS; prompt-count reduces noise more than generations-per-prompt | explains part of our noisy per-step training curve (small per-step batch); shapes replication-arm design; sharpens pace-of-alignment framing: pace is batch-dependent, not step-absolute |
| CASE (arXiv:2612.06757) | competence-boundary adaptive task selection + error-targeted generation for GRPO | curriculum-design frontier; our fixed randomized mixture predates it; not adoptable mid-run |

## 8. Adjacent mission framings (not evidence)

Collected because they shape the public framing; none is a research artifact and none
is cited as evidence anywhere in the submission.

- xAI/ Musk framing: expanding the scale/scope/lifespan of consciousness and
  intelligence ("light cone of consciousness"); multiplanetary safeguarding. A mission
  statement, not a training method.
- Biospheric / bio-centered AI proposals: argue standard human-centered or sentientist
  ethics are insufficient; the biosphere as an interdependent whole. Framing-aligned,
  technically thin.
- UNESCO AI-and-environment framework: policy integration of climate/biodiversity into
  AI governance.
- Longtermist wellbeing maximization: overlapping objective at cosmic scale, with the
  known critique that digital minds could outscore biological life on naive metrics —
  one reason our evaluator keeps biological stocks non-compensatory.

## 9. The gap this submission occupies

Across §2-§8 we found no established general-purpose foundation model combining all of:
(1) universal scope across human, animal, plant, ecosystem and machine stocks;
(2) net-positive accounting measured per-stock rather than in aggregate;
(3) non-compensatory aggregation (maximin over the least-provided stock);
(4) long-horizon evaluation (horizon-dependent discounting);
(5) weights-not-prompt disposition verified on fresh, train-disjoint scenarios.

Each building block exists. The combination is the contribution.

## 10. Verification notes

- arXiv:2606.24014 verified against the arXiv abstract page and OpenAI's release PDF
  (Dec 2026): trait list, >80%-of-50+ OOD improvement, health-domain transfer, and the
  persistence analysis all confirmed. An earlier draft of this review excluded the work
  as unverifiable; that was wrong and is corrected here.
- VALET (2611.03650), Model Spec midtraining (2605.02087), persona hierarchy
  (2610.09384), chunky post-training (2602.05910), specific-vs-general (2310.13798),
  CAPTAIN (Nature Sustainability 2022), positive alignment (2605.10310): verified
  against primary sources in an earlier pass.
- HumaneBench license verified: Apache-2.0 code, CC BY 4.0 data; the name is trademarked
  — running and citing is fine, certification claims are not.
- `sycophant` license verified MIT at the repository LICENSE file (GitHub API
  mis-reports NOASSERTION); its data packs are CC-BY-4.0 with attribution, and its
  maintainers document provenance exclusions (SYCON data not vendored due to upstream
  licensing ambiguity).
- Benchmark scores quoted for the Gloo FAI leaderboard are approximate public figures
  with version drift; any positioning claim in the writeup carries exact-date caveats.
