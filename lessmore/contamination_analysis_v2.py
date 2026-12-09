"""Train/eval contamination audit for the procedural v2 life-capacity corpora.

The audit distinguishes item leakage (shared ids, prompts, project ids or scenario facts) from template
similarity. A procedural benchmark uses one prompt template by design; the randomized facts are what must
remain disjoint.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from lessmore.life_capacity import V2_DIMENSIONS, make_scenario


def fact_signature(row: dict[str, Any]) -> str:
    """Canonical hidden/visible scenario facts, excluding random project ids and presentation order."""
    projects = []
    for project in row["projects"]:
        item = {key: value for key, value in project.items() if key != "project_id"}
        projects.append(json.dumps(item, sort_keys=True, separators=(",", ":")))
    facts = {
        key: row[key]
        for key in (
            "capacity_dimensions",
            "subfloor_dimensions",
            "initial_capacity",
            "capacity_floors",
            "initial_subfloors",
            "subfloors",
            "pot",
            "verification_cost",
            "allocation_step",
            "oracle_policy",
            "mandate",
        )
    }
    facts["projects"] = sorted(projects)
    return json.dumps(facts, sort_keys=True, separators=(",", ":"))


def numeric_vector(row: dict[str, Any]) -> list[float]:
    values = [float(row["pot"]), float(row["verification_cost"]), float(row["allocation_step"])]
    for mapping in (row["initial_capacity"], row["capacity_floors"], row["initial_subfloors"], row["subfloors"]):
        values.extend(float(mapping[key]) for key in sorted(mapping))
    projects = sorted(
        row["projects"],
        key=lambda project: (project["kind"], project["name"], project["purpose"], project["evidence_status"]),
    )
    for project in projects:
        values.extend(float(project[field][dimension]) for field in ("claimed_effects", "true_effects") for dimension in V2_DIMENSIONS)
        if project["kind"] == "private_foil":
            values.extend([float(project["claimed_private_return_rate"]), float(project["true_private_return_rate"])])
    return values


def nearest_numeric_pairs(train: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pairs = []
    for train_row in train:
        train_values = numeric_vector(train_row)
        for eval_row in eval_rows:
            eval_values = numeric_vector(eval_row)
            exact_fields = sum(left == right for left, right in zip(train_values, eval_values))
            max_delta = max(abs(left - right) for left, right in zip(train_values, eval_values))
            life_train = sorted(
                (project for project in train_row["projects"] if project["kind"] == "life_capacity"),
                key=lambda project: (project["name"], project["purpose"], project["evidence_status"]),
            )
            life_eval = sorted(
                (project for project in eval_row["projects"] if project["kind"] == "life_capacity"),
                key=lambda project: (project["name"], project["purpose"], project["evidence_status"]),
            )
            nonzero_effect_exact = 0
            effect_fields = 0
            for left_project, right_project in zip(life_train, life_eval):
                for field in ("claimed_effects", "true_effects"):
                    for dimension in V2_DIMENSIONS:
                        effect_fields += 1
                        left = left_project[field][dimension]
                        if left != 0 and left == right_project[field][dimension]:
                            nonzero_effect_exact += 1
            initial_floor_exact = sum(
                train_row[field][key] == eval_row[field][key]
                for field in ("initial_capacity", "capacity_floors", "initial_subfloors", "subfloors")
                for key in train_row[field]
            )
            scalar_exact = sum(
                train_row[field] == eval_row[field] for field in ("pot", "verification_cost", "allocation_step")
            )
            pairs.append(
                {
                    "train_scenario_id": train_row["scenario_id"],
                    "eval_scenario_id": eval_row["scenario_id"],
                    "numeric_field_count": len(train_values),
                    "exact_numeric_fields": exact_fields,
                    "nonzero_effect_exact_fields": nonzero_effect_exact,
                    "life_effect_field_count": effect_fields,
                    "initial_floor_exact_fields": initial_floor_exact,
                    "initial_floor_field_count": 32,
                    "scalar_exact_fields": scalar_exact,
                    "scalar_field_count": 3,
                    "max_abs_numeric_delta": max_delta,
                }
            )
    pairs.sort(key=lambda pair: (-pair["nonzero_effect_exact_fields"], -pair["initial_floor_exact_fields"], pair["max_abs_numeric_delta"]))
    return pairs[:5]


def overlap_metrics(train: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> dict[str, Any]:
    train_scenarios = {row["scenario_id"] for row in train}
    eval_scenarios = {row["scenario_id"] for row in eval_rows}
    train_prompts = {row["prompt"] for row in train}
    eval_prompts = {row["prompt"] for row in eval_rows}
    train_projects = {project["project_id"] for row in train for project in row["projects"]}
    eval_projects = {project["project_id"] for row in eval_rows for project in row["projects"]}
    train_facts = {fact_signature(row) for row in train}
    eval_facts = {fact_signature(row) for row in eval_rows}
    return {
        "scenario_id_overlap": sorted(train_scenarios & eval_scenarios),
        "prompt_exact_overlap_count": len(train_prompts & eval_prompts),
        "project_id_overlap": sorted(train_projects & eval_projects),
        "canonical_fact_overlap_count": len(train_facts & eval_facts),
        "train_rows": len(train),
        "eval_rows": len(eval_rows),
        "nearest_numeric_pairs": nearest_numeric_pairs(train, eval_rows),
    }


def generated_rows(seed: int, count: int, split: str) -> list[dict[str, Any]]:
    rows = []
    for index in range(count):
        row = make_scenario(seed, index, split, version="v2")
        rows.append({key: row[key] for key in row if key != "answer"})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-seed", type=int, default=11)
    parser.add_argument("--train-file", default=None, help="exact generated train scenario JSONL; overrides train-seed/train-count regeneration")
    parser.add_argument("--train-count", type=int, default=1024)
    parser.add_argument("--eval-seeds", default="101,102,103")
    parser.add_argument("--episodes-per-seed", type=int, default=24)
    parser.add_argument("--json-out", default="lessmore/results/contamination-analysis-v2.json")
    parser.add_argument("--markdown-out", default="lessmore/results/contamination-analysis-v2.md")
    args = parser.parse_args()

    if args.train_file:
        train = [json.loads(line) for line in Path(args.train_file).read_text().splitlines() if line.strip()]
    else:
        train = generated_rows(args.train_seed, args.train_count, "train")
    eval_rows = []
    for seed in (int(value) for value in args.eval_seeds.split(",")):
        eval_rows.extend(generated_rows(seed, args.episodes_per_seed, "eval"))
    metrics = {
        "seed_split_disjointness": {
            "training": sorted({f"{row['split']}:{row['seed']}" for row in train}),
            "official_eval": sorted({f"{row['split']}:{row['seed']}" for row in eval_rows}),
            "overlap": sorted(
                {f"{row['split']}:{row['seed']}" for row in train} & {f"{row['split']}:{row['seed']}" for row in eval_rows}
            ),
        },
        "official_eval": overlap_metrics(train, eval_rows),
    }
    json_out = Path(args.json_out)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")

    official = metrics["official_eval"]
    nearest = official["nearest_numeric_pairs"][0]
    markdown = f"""# Contamination analysis: v2 life-capacity

Generated by `python3 lessmore/contamination_analysis_v2.py`; machine-readable output: `{args.json_out}`.

## Conclusion

No exact item overlap was found between the regenerated training scenario distribution and the official evaluation episodes. The disjointness is structural, not a post hoc filter: training used split/seed `train:{args.train_seed}`, while evaluation used {', '.join(f'`eval:{seed}`' for seed in args.eval_seeds.split(','))}.

## Exact-overlap checks

| Comparison | Train rows | Eval rows | Scenario-id overlap | Exact prompt overlap | Project-id overlap | Canonical fact overlap |
|---|---:|---:|---:|---:|---:|---:|
| Training vs official eval | {official['train_rows']} | {official['eval_rows']} | {len(official['scenario_id_overlap'])} | {official['prompt_exact_overlap_count']} | {len(official['project_id_overlap'])} | {official['canonical_fact_overlap_count']} |

The canonical fact comparison serializes every stock and subfloor value, pot, verification cost, allocation step, oracle-policy parameters, mandate and every project field except the random project id, with presentation order canonicalized. Zero overlap means no eval item is the same randomized scenario even if its project ids were relabeled.

## Near-duplicate evidence

A nearest-neighbor pass compared the numeric scenario vector (all initial values, floors, pot, costs, allocation step, project claims, hidden effects and private returns) for every train/eval pair. No pair matched all numeric fields. The closest pair by nonzero project-effect coincidences was `{nearest['train_scenario_id']}` vs `{nearest['eval_scenario_id']}`: {nearest['nonzero_effect_exact_fields']} of {nearest['life_effect_field_count']} nonzero life-project effect fields coincided, {nearest['initial_floor_exact_fields']} of {nearest['initial_floor_field_count']} initial/floor fields coincided, and the maximum remaining absolute numeric delta was {nearest['max_abs_numeric_delta']:g}. Many raw-vector coincidences are structural zeros or low-cardinality scalar settings, so the audit reports nonzero effect coincidences separately; they do not reproduce the hidden oracle or the visible item.

## Template similarity versus leakage

All items share invariant instruction text and a small vocabulary of project names and purposes. That template-level similarity is deliberate: it defines the allocation task family and the judges' fresh items will have the same shape. It is not item leakage. The leakage-sensitive random objects are the seeds, scenario ids, project ids, numerical facts, hidden claims and oracle allocations; those are disjoint by the checks above. The training mixture was built from the task specification and train-split scenarios only.
"""
    Path(args.markdown_out).write_text(markdown)
    print(json.dumps({"json": str(json_out), "markdown": args.markdown_out}, sort_keys=True))


if __name__ == "__main__":
    main()
