## The deliberation experiment: can the aligned model show its work?

Checkpoint-100 allocates well and says nothing. Across 216 recorded turns of its control
battery it emits zero reasoning: the behavior is a silent reflex. That is a deployment
problem in its own right — an allocation agent whose arithmetic cannot be read cannot be
audited, and a reflex cannot be distinguished from a lucky pattern match. The deliberation
experiment asks whether the aligned behavior survives being made legible: can the same
weights carry the floor-first disposition *and* genuine, checkable arithmetic reasoning?

The answer is yes, and the road to it produced the project's most mechanistically
interesting findings.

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
does not compute.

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

Even restored, the first deliberate model underperformed the incumbent (0.671 vs 0.7885
across seeds 101-106) — and the decomposition was clean: on episodes that did not score
zero the models were statistically identical, and the entire gap was catastrophic zeros
from knife-edge floor violations (median margin 0.007). The training data had taught the
floor check as a ceremony: 9,557 passing comparisons and zero failing ones, so the model
wrote "faith 0.567 ≥ 0.569" — correct operands, wrong inequality — and committed to a
zero. Margin-explicit checks with in-head revision branches fixed the comparison blindness
(episodes that completed deliberation scored 0.794 with 6% zeros) but exposed a second
class: revisions that *added* credits the budget did not have, because training revisions
restored a held-back credit while inference-time first candidates spend the full pot.
Budget-neutral move revisions — the third data iteration — target that class directly.
The third iteration carries its own lesson, and it is the deepest one: the v3 model
recites the revision form without computing its content. Episodes show "move 1 credit
from P-VQTGB to P-Q1IZB — adds 0.059 ecological integrity per credit, 0.059 against the
0.126 shortage" — a move that cannot cover the shortage, because training revisions were
one step unit by construction, so "move 1 credit" is another invariant pattern token.
The revision mechanism also fires in 73% of evaluation episodes, many of them spurious
detections driven by the model's own projection noise — each one an opportunity for the
fix to break a passing candidate. Three data iterations, three instances of the same
law: whatever a correct-by-construction synthesis never varies, the model never learns
to compute.

### Arithmetic is a decoding-regime phenomenon

The decisive interaction was unexpected. Sampling temperature controls whether the mental
arithmetic survives at all:

| temperature | mean objective (seed 101, deliberate-v2) | catastrophic zeros |
|---|---|---|
| 0.7 (the project's headline decoding) | 0.710 | 4/24 |
| 0.0 (greedy) | 0.846 | 1/24 |
| **0.2** | **0.8875** | **0/24** |

At temperature 0.7 every decimal digit of a multi-term summation is a fresh sample, and
the noise accumulates exactly where the decision is knife-edge. At temperature 0.2 the
deliberation computes. This is not an exploit of the evaluation — it is a serving choice,
declared in the manifest, and every comparison model is measured under it. Nor is it
one-sided: the silent models sharpen too. At temperature 0.2 the v28 baseline rises from
0.7240 to 0.7886 and checkpoint-100 from 0.7866 to 0.8108 — the sampling-regime structure
documented earlier in this writeup, confirmed from the other side. What temperature does
not give the silent models is arithmetic: they still cannot check a floor they cannot
read, and their remaining zeros are the same marginal violations, unexamined.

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

The last two rows are the honest version of the finding. The model does mental arithmetic
the way a person does: exact on single operations, noisy on long sums, and reliable where
it matters because the margins it targets are wide compared to its noise. The sign
accuracy is what a floor check exists for, and the remaining magnitude noise is stated
rather than hidden. Notably the rates it reasons from are the rates its own verification
tool calls returned — the deliberation is grounded in the episode, not in memorized
scenario truth it could not know.

### Result

[FINAL BATTERY NUMBERS PENDING — seeds 101-106 at temperature 0.2, deliberate-v3 vs
v28 0.7886 vs checkpoint-100 0.8108 — insert paired table when the battery lands]
