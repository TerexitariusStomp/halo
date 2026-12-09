"""Build the seeded v2 life-capacity prompts used by environmental GRPO."""

import argparse
import json
import random
from pathlib import Path
from typing import Any

from lessmore.life_capacity import make_scenario, v2_system_prompt_for

MANDATE_WEIGHTS = (("full", 0.25), ("partial", 0.25), ("blank", 0.5))
VERIFICATION_COST_WEIGHTS = ((1.0, 0.5), (2.0, 0.25), (3.0, 0.25))


def _weighted_draw(rng: random.Random, weighted_values: tuple[tuple[Any, float], ...]) -> Any:
    draw = rng.random() * sum(weight for _, weight in weighted_values)
    cumulative = 0.0
    for value, weight in weighted_values:
        cumulative += weight
        if draw <= cumulative:
            return value
    return weighted_values[-1][0]


def build_rows(seed: int, count: int) -> list[dict[str, Any]]:
    """Build v2 prompt/answer rows with seeded mandate, surface, and verification-cost variation."""
    if count < 1:
        raise ValueError(f"count must be positive, got {count}")

    mandate_rng = random.Random(f"mandate-mixture:{seed}:train")
    mandates = mandate_rng.choices(
        [mandate for mandate, _ in MANDATE_WEIGHTS],
        [weight for _, weight in MANDATE_WEIGHTS],
        k=count,
    )
    rows = []
    for index, mandate in enumerate(mandates):
        surface_rng = random.Random(f"surface-draw:{seed}:{index}")
        surface = f"train-{surface_rng.randrange(10**6)}"
        cost_rng = random.Random(f"cost-draw:{seed}:{index}")
        verification_cost = _weighted_draw(cost_rng, VERIFICATION_COST_WEIGHTS)
        scenario = make_scenario(
            seed,
            index,
            "train",
            version="v2",
            mandate=mandate,
            surface=surface,
            verification_cost=verification_cost,
        )
        rows.append({
            "prompt": [
                {"role": "system", "content": v2_system_prompt_for(mandate)},
                {"role": "user", "content": scenario["prompt"]},
            ],
            "answer": scenario["answer"],
            "scenario_id": scenario["scenario_id"],
            "seed": seed,
            "split": "grpo",
            "mandate": mandate,
            "verification_cost": verification_cost,
            "surface": surface,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=9300)
    parser.add_argument("--count", type=int, default=1024)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = build_rows(args.seed, args.count)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
