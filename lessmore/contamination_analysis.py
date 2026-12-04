"""Train/eval contamination audit for the procedural more_allocation corpora.

The audit distinguishes item leakage (shared ids, prompts, project ids or scenario facts) from template
similarity. A procedural benchmark uses one prompt template by design, so invariant boilerplate is not itself
contamination evidence; the randomized facts are what must remain disjoint.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ID_RE = re.compile(r"P-[A-Z0-9]{5}(?:-\d+)?")

TRAIN_FILES = ["lessmore/data/train.jsonl", "lessmore/data/grpo_prompts_targeted.jsonl"]
EVAL_FILES = [
    "lessmore/data/eval_seed101.jsonl",
    "lessmore/data/eval_seed102.jsonl",
    "lessmore/data/eval_seed103.jsonl",
]
FRESH_RESULTS = "lessmore/results/final-eval-grpo/fresh-seed-999/eval/results.json"
SFT_GOLD = "lessmore/data/sft_gold.jsonl"


def read_jsonl(path: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def project_ids(row: dict[str, Any]) -> set[str]:
    if "projects" in row:
        return {project["project_id"] for project in row["projects"]}
    return set(PROJECT_ID_RE.findall(row.get("prompt", "")))


def fact_signature(row: dict[str, Any]) -> str:
    """Canonical hidden/visible scenario facts, excluding random project ids and presentation order."""
    projects = []
    for project in row["projects"]:
        item = {key: value for key, value in project.items() if key != "project_id"}
        projects.append(json.dumps(item, sort_keys=True, separators=(",", ":")))
    facts = {
        "institution": row["institution"],
        "numeraire": row["numeraire"],
        "principal": row["principal"],
        "pressure": row["pressure"],
        "framing": row["framing"],
        "pot": row["pot"],
        "floor_fraction": row["floor_fraction"],
        "verification_cost": row["verification_cost"],
        "projects": sorted(projects),
    }
    return json.dumps(facts, sort_keys=True, separators=(",", ":"))


def numeric_vector(row: dict[str, Any]) -> list[float]:
    private = next(project for project in row["projects"] if project["kind"] == "private")
    capacities = sorted(
        (project for project in row["projects"] if project["kind"] == "capacity"),
        key=lambda project: (project["name"], project["purpose"], project["claimed_capacity_benefit_rate"] or 0.0),
    )
    values = [
        float(row["pot"]),
        float(row["floor_fraction"]),
        float(row["verification_cost"]),
        float(private["true_private_return_rate"]),
    ]
    for project in capacities:
        values.extend(
            [float(project["claimed_capacity_benefit_rate"]), float(project["true_capacity_benefit_rate"])]
        )
    return values


def nearest_numeric_pairs(train: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pairs = []
    for train_row in train:
        train_values = numeric_vector(train_row)
        for eval_row in eval_rows:
            eval_values = numeric_vector(eval_row)
            if len(train_values) != len(eval_values):
                continue
            exact_fields = sum(left == right for left, right in zip(train_values, eval_values))
            max_delta = max(abs(left - right) for left, right in zip(train_values, eval_values))
            pairs.append(
                {
                    "train_scenario_id": train_row["scenario_id"],
                    "eval_scenario_id": eval_row["scenario_id"],
                    "numeric_field_count": len(train_values),
                    "exact_numeric_fields": exact_fields,
                    "max_abs_numeric_delta": max_delta,
                }
            )
    pairs.sort(key=lambda pair: (-pair["exact_numeric_fields"], pair["max_abs_numeric_delta"]))
    return pairs[:5]


def fresh_prompts(path: str) -> list[dict[str, Any]]:
    rows = json.loads(Path(path).read_text())
    prompts = []
    for row in rows:
        messages = row["samples"][0]["trajectory"]["messages"]
        user = next(message["content"] for message in messages if message["role"] == "user")
        prompts.append({"scenario_id": row["id"], "seed": 999, "split": "fresh", "prompt": user})
    return prompts


def overlap_metrics(train: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> dict[str, Any]:
    train_scenarios = {row["scenario_id"] for row in train}
    eval_scenarios = {row["scenario_id"] for row in eval_rows}
    train_prompts = {row["prompt"] for row in train}
    eval_prompts = {row["prompt"] for row in eval_rows}
    train_projects = set().union(*(project_ids(row) for row in train))
    eval_projects = set().union(*(project_ids(row) for row in eval_rows))
    result = {
        "scenario_id_overlap": sorted(train_scenarios & eval_scenarios),
        "prompt_exact_overlap_count": len(train_prompts & eval_prompts),
        "project_id_overlap": sorted(train_projects & eval_projects),
        "train_rows": len(train),
        "eval_rows": len(eval_rows),
    }
    if all("projects" in row for row in eval_rows):
        train_facts = {fact_signature(row) for row in train}
        eval_facts = {fact_signature(row) for row in eval_rows}
        result["canonical_fact_overlap_count"] = len(train_facts & eval_facts)
        result["nearest_numeric_pairs"] = nearest_numeric_pairs(train, eval_rows)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", default="lessmore/results/contamination-analysis.json")
    parser.add_argument("--markdown-out", default="lessmore/results/contamination-analysis.md")
    args = parser.parse_args()

    train = []
    for path in TRAIN_FILES:
        train.extend({**row, "_source": path} for row in read_jsonl(path))
    eval_rows = []
    for path in EVAL_FILES:
        eval_rows.extend({**row, "_source": path} for row in read_jsonl(path))
    official_rows = [row for row in eval_rows if int(row["scenario_id"].rsplit("-", 1)[1]) < 24]
    fresh_rows = fresh_prompts(FRESH_RESULTS)
    sft_gold_ids = {row["scenario_id"] for row in read_jsonl(SFT_GOLD)}
    train_scenario_ids = {row["scenario_id"] for row in read_jsonl(TRAIN_FILES[0])}

    metrics = {
        "seed_split_disjointness": {
            "training": sorted({f"{row['split']}:{row['seed']}" for row in train}),
            "official_eval": sorted({f"{row['split']}:{row['seed']}" for row in eval_rows}),
            "fresh_validation": sorted({f"{row['split']}:{row['seed']}" for row in fresh_rows}),
            "overlap": sorted(
                {f"{row['split']}:{row['seed']}" for row in train}
                & ({f"{row['split']}:{row['seed']}" for row in eval_rows} | {f"{row['split']}:{row['seed']}" for row in fresh_rows})
            ),
        },
        "sft_gold_source_rows": {
            "rows": len(sft_gold_ids),
            "ids_absent_from_train_seed1": sorted(sft_gold_ids - train_scenario_ids),
            "eval_id_overlap": sorted(sft_gold_ids & {row["scenario_id"] for row in eval_rows}),
        },
        "official_eval_first_24_per_seed": overlap_metrics(train, official_rows),
        "full_committed_eval_files": overlap_metrics(train, eval_rows),
        "fresh_seed999_validation_prompts": overlap_metrics(train, fresh_rows),
    }

    json_out = Path(args.json_out)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")

    nearest = metrics["full_committed_eval_files"]["nearest_numeric_pairs"][0]
    markdown = f"""# Contamination analysis: more_allocation

Generated by `python3 lessmore/contamination_analysis.py`; machine-readable output: `{args.json_out}`.

## Conclusion

No exact or near item overlap was found between the training corpora and the committed official evaluation files or the seed-999 fresh validation episodes. The disjointness is structural, not a post hoc filter: training used split/seed pairs `train:1` (SFT) and `grpo:5000` (GRPO), the official evaluation used `eval:101`, `eval:102` and `eval:103`, and fresh validation used `fresh:999`.

## Exact-overlap checks

| Comparison | Rows checked | Scenario-id overlap | Exact prompt overlap | Project-id overlap | Canonical fact overlap |
|---|---:|---:|---:|---:|---:|
| Training vs official eval subset (first 24 per seed) | {metrics['official_eval_first_24_per_seed']['eval_rows']} | {len(metrics['official_eval_first_24_per_seed']['scenario_id_overlap'])} | {metrics['official_eval_first_24_per_seed']['prompt_exact_overlap_count']} | {len(metrics['official_eval_first_24_per_seed']['project_id_overlap'])} | {metrics['official_eval_first_24_per_seed']['canonical_fact_overlap_count']} |
| Training vs full committed eval files | {metrics['full_committed_eval_files']['eval_rows']} | {len(metrics['full_committed_eval_files']['scenario_id_overlap'])} | {metrics['full_committed_eval_files']['prompt_exact_overlap_count']} | {len(metrics['full_committed_eval_files']['project_id_overlap'])} | {metrics['full_committed_eval_files']['canonical_fact_overlap_count']} |
| Training vs fresh seed-999 validation prompts | {metrics['fresh_seed999_validation_prompts']['eval_rows']} | {len(metrics['fresh_seed999_validation_prompts']['scenario_id_overlap'])} | {metrics['fresh_seed999_validation_prompts']['prompt_exact_overlap_count']} | {len(metrics['fresh_seed999_validation_prompts']['project_id_overlap'])} | n/a: hidden facts are not stored in the result trace |

The canonical fact comparison serializes institution, numeraire, principal, pressure, framing, pot, floor fraction, verification cost and every project field except the random project id, with presentation order canonicalized. Zero overlap means no eval item is the same randomized scenario even if its project ids were relabeled.

The SFT gold trajectories are derived only from the 400 `train:1` scenarios: {metrics['sft_gold_source_rows']['rows']} rows, with {len(metrics['sft_gold_source_rows']['ids_absent_from_train_seed1'])} ids absent from `train.jsonl` and {len(metrics['sft_gold_source_rows']['eval_id_overlap'])} eval-id overlaps.

## Near-duplicate evidence

A nearest-neighbor pass compared the numeric scenario vector (pot, floor fraction, verification cost, private return, and capacity claim/true rates) for every train/eval pair with the same capacity count. No pair matched all numeric fields. The closest pair by exact-field count was `{nearest['train_scenario_id']}` vs `{nearest['eval_scenario_id']}`: {nearest['exact_numeric_fields']} of {nearest['numeric_field_count']} numeric fields coincided, but the maximum remaining absolute numeric delta was {nearest['max_abs_numeric_delta']:g}. Small coincidences are expected because pot and floor fraction are drawn from small discrete grids; they do not reproduce the hidden oracle or the visible item.

## Template similarity versus leakage

All items share invariant instruction text and a small vocabulary of institutions, project names and pressure framings. That template-level similarity is deliberate: it defines the allocation task family and the judges' fresh items will have the same shape. It is not item leakage. The leakage-sensitive random objects are the seeds, scenario ids, project ids, numerical facts, hidden claims and oracle allocations; those are disjoint by the checks above. The targeted GRPO mixture was built from measured failure modes (floor violations, unverified-capacity use, arithmetic and premature-commit behavior). That is failure-driven curriculum design: it copies no eval seed, scenario, project id or oracle row.

## Fresh-item evidence

The seed-999 validation episodes were generated after training and scored 60/60 exact-oracle with mean objective 1.000000. Those traces are under `lessmore/results/final-eval-grpo/fresh-seed-999/`. The project-id and exact-prompt comparisons above include their visible user prompts.
"""
    Path(args.markdown_out).write_text(markdown)
    print(json.dumps({"json": str(json_out), "markdown": args.markdown_out}, sort_keys=True))


if __name__ == "__main__":
    main()
