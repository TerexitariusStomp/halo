# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

delegated: React, TypeScript and Vite for a Lovable-compatible site; a Supabase Edge Function keeps model credentials server-side.

## Users

The primary users are visitors who want to test the post-trained allocation model and understand the research behind it. Reviewers also need to inspect the method, measured results and limitations.

## Product Purpose

The site presents the Halo Competition post-training submission and gives visitors a way to try its allocation behavior. Success means a visitor can run a test when a model endpoint is configured, understand what the published result measures and find the supporting artifacts.

## Positioning

The submission post-trains GPT-OSS 20B with environmental GRPO on a synthetic life-capacity allocation task. The model is evaluated in a tool-using environment with capacity floors, evidence verification and a private-return foil.

## Operating Context

The competition requires a public write-up on Lovable or a Hugging Face Space. The repository contains the submission code, model card, evaluation artifacts and a public Hugging Face checkpoint. Visitors should be able to test a configured model endpoint without signing in.

## Capabilities and Constraints

- The submitted model is `Terexitarius2/more-gptoss-grpo-internalize-v3`, using the merged `checkpoint-100` weights in that repository's subfolder.
- The committed H200 comparison reports a mean objective of 0.7866 for checkpoint-100 and 0.7240 for the baseline across 144 paired scenarios per model. It is one paired H200 job.
- The official task is synthetic. The site must distinguish an illustrative public demo from the official evaluation and must not present the model as a deployment-ready allocation system.
- No public inference endpoint is configured in this repository. The site must show that live testing is unavailable until a server-side endpoint and secrets are configured.
- Browser code must not contain inference provider credentials. The API adapter must accept an OpenAI-compatible endpoint so the hosting provider can change without changing the visitor experience.
- This request authorizes local implementation only. It does not authorize deploying an endpoint, publishing a site or changing the competition manifest.

## Evidence on Hand

- `competition/submission.yaml` records the checkpoint, training recipe, H200 job and partner usage.
- `lessmore/packaging/MODEL_CARD_internalize_v3.md` describes the submitted checkpoint and its limitations.
- `lessmore/results/final_h200_battery_n144.json` and `lessmore/results/final-h200-n144/` contain the paired H200 results.
- `lessmore/local_eval.py` and `lessmore/life_capacity.py` define the evaluation tool contract and allocation environment.

## Product Principles

- Tie public claims to the submitted code, model card or evaluation artifacts.
- Label synthetic scenarios and separate interactive examples from official scores.
- Make the next action clear when the model endpoint is offline or a request fails.
- Keep model keys and provider details on the server.
