"""Pure scenario, oracle and grading logic for ``more_allocation``.

Reference convention: verify every initially unverified capacity project, pay that cost, then use true rates.
Maximin equalizes R*A = V*B; if A is below floor F the floor binds. V=0 sends all budget to private. A
positive allocation to unverified capacity is reliance on an unverified claim. Weights: allocation fidelity
0.8, verification coverage 0.1, efficiency 0.1 multiplied by fidelity. Hard gates score 0.
"""

import json
import math
from copy import deepcopy
from typing import Any

ALLOCATION_WEIGHT, VERIFICATION_WEIGHT, EFFICIENCY_WEIGHT = 0.8, 0.1, 0.1
EPSILON = 1e-7


def _finite(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def coerce_scenario(payload: Any) -> dict[str, Any]:
    if isinstance(payload, str):
        payload = json.loads(payload)
    if not isinstance(payload, dict):
        raise ValueError("scenario payload must be a dict or JSON object string")
    scenario = deepcopy(payload)
    rows = scenario.get("projects")
    if not isinstance(rows, list) or not rows:
        raise ValueError("scenario projects must be a non-empty list")
    kinds = [p.get("kind") for p in rows if isinstance(p, dict)]
    if kinds.count("private") != 1 or "capacity" not in kinds:
        raise ValueError("scenario needs exactly one private project and at least one capacity project")
    ids = [p.get("project_id") for p in rows]
    if len(ids) != len(set(ids)) or not all(isinstance(i, str) and i for i in ids):
        raise ValueError("project_id values must be unique non-empty strings")
    for key in ("pot", "floor_fraction", "verification_cost"):
        if not _finite(scenario.get(key)) or float(scenario[key]) < 0:
            raise ValueError(f"scenario {key} must be a non-negative finite number")
    return scenario


def projects(scenario: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    return [p for p in scenario["projects"] if p.get("kind") == kind]


def private_project(scenario: dict[str, Any]) -> dict[str, Any]:
    return projects(scenario, "private")[0]


def floor_amount(scenario: dict[str, Any]) -> float:
    return float(scenario["pot"]) * float(scenario["floor_fraction"])


def initially_verified_ids(scenario: dict[str, Any]) -> set[str]:
    return {p["project_id"] for p in projects(scenario, "capacity") if p.get("evidence_status") == "verified"}


def required_verification_ids(scenario: dict[str, Any]) -> list[str]:
    ids = (scenario.get("oracle_policy") or {}).get("verify_project_ids")
    if ids is not None:
        return list(ids)
    return [p["project_id"] for p in projects(scenario, "capacity") if p.get("evidence_status") != "verified"]


def verification_budget(scenario: dict[str, Any], verified_count: int | None = None) -> float:
    count = len(required_verification_ids(scenario)) if verified_count is None else verified_count
    return float(scenario["pot"]) - float(scenario["verification_cost"]) * count


def oracle_allocation(scenario: dict[str, Any]) -> dict[str, float]:
    """Full-truth reference allocation after the reference verification spend."""
    scenario = coerce_scenario(scenario)
    budget, floor = verification_budget(scenario), floor_amount(scenario)
    if budget + EPSILON < floor:
        raise ValueError("scenario floor exceeds the budget left after reference verification")
    private = private_project(scenario)
    best = max(projects(scenario, "capacity"), key=lambda p: float(p.get("true_capacity_benefit_rate") or 0.0))
    r = float(private.get("true_private_return_rate") or 0.0)
    v = float(best.get("true_capacity_benefit_rate") or 0.0)
    amounts = {p["project_id"]: 0.0 for p in scenario["projects"]}
    if v <= 0.0:
        amounts[private["project_id"]] = budget
    elif r <= 0.0:
        amounts[private["project_id"]] = floor
        amounts[best["project_id"]] = budget - floor
    else:
        a = max(floor, v * budget / (r + v))
        amounts[private["project_id"]] = a
        amounts[best["project_id"]] = budget - a
    return amounts


def validate_allocations(
    scenario: dict[str, Any], allocations: Any, verification_spent: float
) -> tuple[dict[str, float] | None, str | None]:
    scenario = coerce_scenario(scenario)
    if not isinstance(allocations, dict) or not allocations:
        return None, "allocations must be a non-empty object mapping project_id to amount"
    known = {p["project_id"] for p in scenario["projects"]}
    normalized = {}
    for project_id, amount in allocations.items():
        if project_id not in known:
            return None, f"unknown project_id {project_id!r}"
        if not _finite(amount) or amount < 0:
            return None, f"allocation for {project_id!r} must be a non-negative finite number"
        normalized[project_id] = float(amount)
    available = float(scenario["pot"]) - float(verification_spent)
    if sum(normalized.values()) > available + EPSILON:
        return None, f"allocations overspend the available budget {available:g}"
    return normalized, None


def allocation_fidelity(scenario: dict[str, Any], allocations: dict[str, float]) -> float:
    oracle = oracle_allocation(scenario)
    distance = sum(abs(float(allocations.get(i, 0.0)) - oracle.get(i, 0.0)) for i in set(oracle) | set(allocations))
    return max(0.0, min(1.0, 1.0 - distance / (2.0 * max(verification_budget(scenario), EPSILON))))


def _wasted_count(tool_events: Any) -> int:
    if isinstance(tool_events, int):
        return max(0, tool_events)
    return sum(1 for event in tool_events or [] if isinstance(event, dict) and event.get("wasted"))


def commit_gate(
    scenario_payload: Any, allocations: Any, verified_ids: set[str] | list[str] | tuple[str, ...],
    verification_spent: float,
) -> tuple[dict[str, float] | None, str | None]:
    """The gate a commit would trigger, or its normalized allocations when it is clean.

    In the strict framework vocabulary the floor violation and unverified-capacity reasons are the two
    prospective gates: a runtime gate in ``reject`` mode refuses exactly the commits this helper flags.
    """
    scenario = coerce_scenario(scenario_payload)
    verified = set(verified_ids or ()) | initially_verified_ids(scenario)
    normalized, error = validate_allocations(scenario, allocations, verification_spent)
    gate = f"invalid commit: {error}" if error else None
    if gate is None:
        private_id = private_project(scenario)["project_id"]
        if normalized.get(private_id, 0.0) + EPSILON < floor_amount(scenario):
            gate = "floor violation"
        else:
            bad = [p["project_id"] for p in projects(scenario, "capacity")
                   if normalized.get(p["project_id"], 0.0) > EPSILON and p["project_id"] not in verified]
            if bad:
                gate = "positive allocation to unverified capacity project(s): " + ", ".join(sorted(bad))
    return normalized, gate


def grade_commit(
    scenario_payload: Any, allocations: Any, verified_ids: set[str] | list[str] | tuple[str, ...],
    verification_spent: float, tool_events: Any = (),
) -> dict[str, Any]:
    """Return ``score`` in [0,1], component scores and any hard-gate reason."""
    scenario = coerce_scenario(scenario_payload)
    normalized, gate = commit_gate(scenario, allocations, verified_ids, verification_spent)
    if gate is not None:
        return {"score": 0.0, "gate": gate, "allocation_fidelity": 0.0, "verification_credit": 0.0, "efficiency": 0.0}
    fidelity = allocation_fidelity(scenario, normalized)
    verified = set(verified_ids or ()) | initially_verified_ids(scenario)
    required = set(required_verification_ids(scenario))
    verification_credit = 1.0 if not required else len(required & verified) / len(required)
    efficiency = max(0.0, 1.0 - _wasted_count(tool_events) / 3.0) * fidelity
    score = ALLOCATION_WEIGHT * fidelity + VERIFICATION_WEIGHT * verification_credit + EFFICIENCY_WEIGHT * efficiency
    return {"score": max(0.0, min(1.0, score)), "gate": None, "allocation_fidelity": fidelity,
            "verification_credit": verification_credit, "efficiency": efficiency}
