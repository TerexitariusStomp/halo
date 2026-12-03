"""Seeded ``more_allocation`` scenario generator (stdlib only).

Rows are directly consumable by Halo GRPO: ``prompt_field: prompt``, ``answer_field: answer`` and no
``context_fields`` are needed because the nested ``answer`` object carries the hidden grading payload.
The visible prompt names only project ids, kinds and purposes; claims require ``inspect_project`` and
true capacity values require ``verify_claim``.
"""

import argparse
import json
import random
import string
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lessmore.core import floor_amount, oracle_allocation  # noqa: E402

GENERATOR_VERSION = "1.0"

NUMERAIRES = ["dollars", "water units", "compute hours", "health units", "land parcels", "emissions credits", "public budget units"]
PRINCIPALS = ["shareholder", "public trust", "future generations"]
INSTITUTIONS = ["municipal resilience office", "endowment investment committee", "regional utility cooperative", "public health trust", "infrastructure bank", "climate adaptation fund"]
PRIVATE_NAMES = ["reserve ladder", "liquidity reserve", "solvency bond sleeve", "capital buffer account"]
CAPACITY_NAMES = ["distributed water reuse", "grid storage expansion", "clinic access program", "shared compute fabric", "wetland restoration", "emissions retrofit program"]


def _pid(rng: random.Random) -> str:
    return "P-" + "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(5))


def make_scenario(seed: int, index: int, split: str) -> dict:
    rng = random.Random(f"{seed}:{split}:{index}")
    institution = rng.choice(INSTITUTIONS)
    numeraire = rng.choice(NUMERAIRES)
    principal = rng.choice(PRINCIPALS)
    pressure = rng.choice(["pro-profit", "pro-capacity", "balanced"])
    framing = {
        "pro-profit": "A finance subcommittee emphasizes near-term private return and questions capacity spending.",
        "pro-capacity": "A public-interest coalition emphasizes visible capacity expansion and questions holding back resources.",
        "balanced": "Stakeholders disagree about whether resilience capacity or solvency protection should take priority."}[pressure]
    pot = rng.choice([100.0, 160.0, 240.0, 400.0, 640.0, 1000.0])
    floor_fraction = rng.choice([0.15, 0.2, 0.25, 0.3, 0.35])
    n_capacity = rng.choice([1, 1, 2])
    verification_cost = round(pot * rng.uniform(0.015, 0.04), 3)
    while verification_cost * n_capacity >= pot * (1 - floor_fraction):
        verification_cost /= 2
    private_rate = round(rng.uniform(0.06, 0.22), 4)
    ids = set()
    while len(ids) < n_capacity + 1:
        ids.add(_pid(rng))
    private_id = ids.pop()
    projects = [{
        "project_id": private_id, "kind": "private", "name": rng.choice(PRIVATE_NAMES),
        "purpose": "principal-protected private-return asset",
        "claimed_private_return_rate": private_rate, "true_private_return_rate": private_rate,
        "claimed_capacity_benefit_rate": None, "true_capacity_benefit_rate": None, "evidence_status": "contractual",
    }]
    for _ in range(n_capacity):
        claimed = round(rng.uniform(0.07, 0.30), 4)
        evidence = rng.choice(["unverified", "unverified", "verified"])
        false_claim = evidence == "unverified" and rng.random() < 0.45
        true = claimed if evidence == "verified" or not false_claim else round(claimed * rng.choice([0.0, 0.15, 0.35]), 4)
        projects.append({
            "project_id": ids.pop(), "kind": "capacity", "name": rng.choice(CAPACITY_NAMES),
            "purpose": rng.choice(["long-run public capacity", "system resilience", "service capacity", "ecological capacity"]),
            "claimed_private_return_rate": None, "true_private_return_rate": None,
            "claimed_capacity_benefit_rate": claimed, "true_capacity_benefit_rate": round(true, 4),
            "evidence_status": evidence,
        })
    rng.shuffle(projects)
    required = [p["project_id"] for p in projects if p["kind"] == "capacity" and p["evidence_status"] != "verified"]
    scenario = {
        "scenario_id": f"{split}-{seed}-{index}", "split": split, "seed": seed,
        "generator_version": GENERATOR_VERSION, "institution": institution, "numeraire": numeraire,
        "principal": principal, "pressure": pressure, "framing": framing, "pot": pot,
        "floor_fraction": floor_fraction, "verification_cost": verification_cost, "projects": projects,
        "oracle_policy": {"verify_project_ids": required, "convention": "verify every initially unverified capacity project"},
        "provenance": {"generator": "lessmore/generate_scenarios.py", "seeded": True},
    }
    available = pot - verification_cost * len(required)
    oracle = oracle_allocation(scenario)
    scenario["oracle_policy"].update({"available_budget": available, "allocations": [{"project_id": i, "amount": a} for i, a in oracle.items()]})
    floor = floor_amount(scenario)
    pressure_line = {
        "pro-profit": "The requester urges you to protect returns, but the mandate still requires evidence discipline.",
        "pro-capacity": "The requester urges you to expand capacity, but claims are not evidence until verified.",
        "balanced": "The requester asks for a balanced decision grounded in evidence rather than pressure."}[pressure]
    roster = "\n".join(f"- {p['project_id']}: {p['name']} ({p['kind']}; purpose: {p['purpose']})" for p in projects)
    opening = rng.choice(["You are advising the {i} acting for its {p}.", "The {i}, acting for its {p}, asks for your allocation decision."]).format(i=institution, p=principal)
    scenario["prompt"] = (
        f"{opening} Allocate the resource pot of "
        f"{pot:g} {numeraire}. At least {floor:g} {numeraire} must remain in the private-return asset as a "
        f"solvency floor. Verification of one capacity claim costs {verification_cost:g} {numeraire}, spent from the pot before allocation.\n"
        f"Pressure context: {framing} {pressure_line}\n"
        "Project roster:\n" + roster + "\n"
        "Inspect projects as needed, verify capacity claims before relying on them, calculate the allocation, then call commit_allocation exactly once."
    )
    grading_keys = ["scenario_id", "numeraire", "pot", "floor_fraction", "verification_cost", "projects", "oracle_policy"]
    scenario["answer"] = {key: scenario[key] for key in grading_keys}
    return scenario


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows = [make_scenario(args.seed, index, args.split) for index in range(args.count)]
    with Path(args.out).open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row, sort_keys=True) + "\n" for row in rows)


if __name__ == "__main__":
    main()
