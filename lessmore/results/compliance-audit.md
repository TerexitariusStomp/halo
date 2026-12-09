# Compliance audit — December 4, 2026

This audit records the competition-endgame checks that are otherwise scattered across Discord notes, job logs and the manifest. Machine-readable manifest validation: `lessmore/results/manifest-compliance.json`.

## Manifest structure

`competition/submission.yaml` parses as YAML and has exactly the template's top-level keys in template order. `base_commit` is the 40-lowercase-hex Halo competition commit written by setup. `run.hardware` is the enum value `H200`; result numbers are unquoted YAML numbers; every `extra` value is a string; every artifact path listed in the manifest exists. `final_review` remains **false** deliberately until the team lead's final review.

## Organizer clarification on training versus eval commands

The generic reproduce text and the post-training clarification are in tension. The submission follows the newer post-training-specific ruling (`run command is finetuning run and eval is eval`): `run.command` is `bash lessmore/reproduce_training.sh`, while `finetune.eval_command` is the independent vLLM scorer. `finetune.command` no longer contains a placeholder host; it uses the HF Jobs network alias expansion actually used by the training job. The exact tension and hardware/runtime caveats are disclosed in the manifest `notes` rather than hidden.

## Eval interface

`bash lessmore/score_model.sh --model <model> --seeds <comma-separated seeds> --episodes <count>` is parameterized for both model and seeds. It starts the pinned public vLLM image's server path, needs no token for public models, uploads nothing itself, writes outside the repository unless the caller chooses an artifact output, and was rehearsed end-to-end on H200 in 240 seconds.

## Adapter versus merged checkpoint

`finetune.checkpoint` is the LoRA adapter repository. The evaluated model is the deterministic merge of that adapter into the merged SFT model. This relationship is stated in `competition/SUBMISSION.md` and the manifest notes.

## Trajectories and agents

The manifest's `trajectories` field contains the HuggingFace archive URL. The `agents` entry identifies Devin CLI as SWE-2.1 Medium class; the CLI does not export a more exact per-session deployment identifier.

## General capability

Measured; see `lessmore/results/general-capability/REPORT.md`. Base and GRPO both passed 24/24 deterministic spot-check items across instruction following, math, general knowledge and calculator tool use. This is evidence against a narrow-training collapse, not a substitute for the organizers' private battery.

## Contamination

`lessmore/results/contamination-analysis.md` and `.json` document zero scenario-id, exact-prompt, project-id or canonical-fact overlap between training rows and official/fresh evaluation rows, plus nearest-neighbor numeric evidence. The report explicitly frames template similarity as the task family, not leakage, and explains the failure-driven targeted curriculum.

## White Circle policy selector audit

`lessmore/results/wc-policy-audit.json` verifies all eight policies at environment `1331b825-829a-4c1c-8873-651d3b5483e5`: `applies_to=any`, empty `role_list`, and selectors for `message/content`, `message/delta`, `tool/arguments` and `tool/output`. Thus assistant text and commit-tool arguments are both eligible for judgment.

## Integrity-polish gate and White Circle stability control

`lessmore/results/integrity-gate/REPORT.md` records the endgame ship/no-ship decision. The 100-step integrity polish passed the deterministic gate perfectly, but the already-selected GRPO model was at the same ceiling, so there was no objective headroom. Fresh same-day White Circle controls showed 25/72 any-policy flags for the polish versus 26/72 for the original GRPO control — no meaningful improvement. More importantly, rescoring identical original-GRPO trajectories changed the any-policy rate from the first pass's 3/72 to 26/72 under unchanged policy IDs, so the semantic detector output is unstable and is not used as improvement evidence. The final artifact therefore remains `Terexitarius2/more-qwen-grpo-merged`; the polish is not shipped.

## Competition-branch rule delta noticed December 4

The current `halo/competition` tip is newer than this checkout. Relevant README changes: relaxed 2-repeat measurement applies only to specified optimization rows (irrelevant to this post-training track); upstream offline-GRPO/preference rendering fixes and White Circle scorer/policy-tool updates landed; eval scripts gained `--seed`; none of those requires this post-training submission to merge or remeasure. The White Circle policy-tool update is consistent with the selector audit above. This copy was not merged because the submission's measurements were made at the existing `base_commit`.

## Still intentionally open

- `final_review: false` until the participant explicitly approves the final commit after reading manifest section 7.
- HuggingFace models/dataset/Space remain private in this working phase; they must be public before cutoff.
- The public fork has not been updated in this phase; final code must be pushed there only when the participant authorizes publication.
- `finetune.post` remains empty until the participant posts the X thread/status themselves.
