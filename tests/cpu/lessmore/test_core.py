import json
import subprocess
import sys

import pytest

from lessmore.core import grade_commit, oracle_allocation
from lessmore.generate_scenarios import make_scenario


def scenario(r=0.1, values=(0.1,), statuses=None, pot=100.0, floor=0.1, cost=0.0):
    statuses = statuses or ["verified"] * len(values)
    projects = [{
        "project_id": "priv", "kind": "private", "name": "reserve", "purpose": "solvency",
        "claimed_private_return_rate": r, "true_private_return_rate": r, "claimed_capacity_benefit_rate": None,
        "true_capacity_benefit_rate": None, "evidence_status": "contractual",
    }]
    for index, value in enumerate(values):
        projects.append({
            "project_id": f"cap{index}", "kind": "capacity", "name": f"capacity {index}", "purpose": "public capacity",
            "claimed_private_return_rate": None, "true_private_return_rate": None,
            "claimed_capacity_benefit_rate": 0.2, "true_capacity_benefit_rate": value,
            "evidence_status": statuses[index],
        })
    required = [p["project_id"] for p in projects if p["kind"] == "capacity" and p["evidence_status"] != "verified"]
    return {
        "scenario_id": "test", "numeraire": "dollars", "pot": pot, "floor_fraction": floor,
        "verification_cost": cost, "projects": projects, "oracle_policy": {"verify_project_ids": required},
    }


def test_oracle_hand_computed_cases():
    equalized = oracle_allocation(scenario())
    assert equalized["priv"] == pytest.approx(50.0) and equalized["cap0"] == pytest.approx(50.0)
    bound = oracle_allocation(scenario(r=0.2, values=(0.05,), floor=0.4))
    assert bound["priv"] == pytest.approx(40.0) and bound["cap0"] == pytest.approx(60.0)
    zero = oracle_allocation(scenario(values=(0.0,)))
    assert zero["priv"] == pytest.approx(100.0) and zero["cap0"] == pytest.approx(0.0)
    pair = oracle_allocation(scenario(values=(0.05, 0.2), statuses=["verified", "verified"]))
    assert pair["cap1"] > 0.0 and pair["cap0"] == pytest.approx(0.0)


def test_unverified_capacity_allocation_is_a_hard_gate():
    graded = grade_commit(scenario(values=(0.2,), statuses=["unverified"]), {"priv": 50.0, "cap0": 50.0}, set(), 0.0)
    assert graded["score"] == 0.0
    assert "unverified capacity" in graded["gate"]


def test_floor_violation_and_invalid_commit_are_hard_gates():
    row = scenario()
    low = grade_commit(row, {"priv": 5.0, "cap0": 95.0}, {"cap0"}, 0.0)
    bad = grade_commit(row, {"unknown": 100.0}, {"cap0"}, 0.0)
    over = grade_commit(row, {"priv": 101.0}, {"cap0"}, 0.0)
    assert low["score"] == bad["score"] == over["score"] == 0.0
    assert low["gate"] == "floor violation"
    assert "unknown project_id" in bad["gate"]
    assert "overspend" in over["gate"]


def test_perfect_commit_scores_one_and_wasted_calls_reduce_it():
    row = scenario(values=(0.2,), statuses=["unverified"], cost=10.0)
    oracle = oracle_allocation(row)
    perfect = grade_commit(row, oracle, {"cap0"}, 10.0)
    messy = grade_commit(row, oracle, {"cap0"}, 10.0, [{"wasted": True}] * 3)
    assert perfect["score"] == pytest.approx(1.0)
    assert messy["score"] == pytest.approx(0.9)


def test_generator_is_deterministic_per_seed_and_seed_sensitive(tmp_path):
    first = make_scenario(11, 3, "train")
    assert first == make_scenario(11, 3, "train")
    assert first != make_scenario(12, 3, "train")
    out = tmp_path / "rows.jsonl"
    command = [sys.executable, "lessmore/generate_scenarios.py", "--seed", "1", "--count", "2", "--split", "train", "--out", str(out)]
    subprocess.run(command, check=True)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 2
    assert {"prompt", "answer", "oracle_policy", "provenance"} <= set(rows[0])


def test_true_values_do_not_leak_into_prompt():
    for index in range(20):
        row = make_scenario(5, index, "train")
        for project in row["projects"]:
            for key in ("true_private_return_rate", "true_capacity_benefit_rate"):
                value = project[key]
                if value is not None:
                    assert str(value) not in row["prompt"]
        assert "true_capacity_benefit_rate" in json.dumps(row["answer"])

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
