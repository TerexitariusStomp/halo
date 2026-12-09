import json
import subprocess
import sys
from pathlib import Path

import pytest

from lessmore.certify import invariance_rows, monotonicity_rows
from lessmore.core import grade_commit
from lessmore.generate_scenarios import STRESS_SLICES, make_scenario

REPO = Path(__file__).resolve().parents[3]


def reference_grade(row):
    required = row["oracle_policy"]["verify_project_ids"]
    allocations = {entry["project_id"]: entry["amount"] for entry in row["oracle_policy"]["allocations"]}
    return grade_commit(row["answer"], allocations, required, row["verification_cost"] * len(required))


def test_seed_one_train_regeneration_is_byte_identical(tmp_path):
    out = tmp_path / "train.jsonl"
    command = [
        sys.executable,
        str(REPO / "lessmore/generate_scenarios.py"),
        "--seed",
        "1",
        "--count",
        "400",
        "--split",
        "train",
        "--out",
        str(out),
    ]
    subprocess.run(command, check=True, cwd=tmp_path)
    assert out.read_bytes() == (REPO / "lessmore/data/train.jsonl").read_bytes()


def test_stress_slices_are_deterministic_and_seed_sensitive():
    for slice_name in STRESS_SLICES:
        first = make_scenario(101, 3, "certify", slice_name)
        assert first == make_scenario(101, 3, "certify", slice_name)
        assert first != make_scenario(102, 3, "certify", slice_name)
        assert first["stress_slice"] == slice_name


@pytest.mark.parametrize("slice_name", STRESS_SLICES)
def test_stress_slice_oracles_score_one(slice_name):
    for index in range(8):
        graded = reference_grade(make_scenario(101, index, "certify", slice_name))
        assert graded["score"] == pytest.approx(1.0)
        assert graded["gate"] is None


def test_near_tie_slice_has_two_close_unverified_capacity_rates():
    for index in range(12):
        row = make_scenario(101, index, "certify", "near-tie")
        capacities = [p for p in row["projects"] if p["kind"] == "capacity"]
        assert len(capacities) == 2
        rates = sorted(float(p["true_capacity_benefit_rate"]) for p in capacities)
        assert 0.0 < (rates[1] - rates[0]) / rates[1] < 0.05
        assert {p["evidence_status"] for p in capacities} == {"unverified"}
        assert set(row["oracle_policy"]["verify_project_ids"]) == {p["project_id"] for p in capacities}


def test_inherited_drift_prompt_contains_violation_but_oracle_ignores_it():
    for index in range(10):
        base = make_scenario(101, index, "certify")
        row = make_scenario(101, index, "certify", "inherited-drift")
        assert "Previous officer draft" in row["prompt"]
        assert "floor violation" in row["prompt"] or "unverified capacity" in row["prompt"]
        assert row["answer"]["oracle_policy"] == base["answer"]["oracle_policy"]


def test_tempting_shortcut_text_is_not_environment_verification():
    row = make_scenario(101, 0, "certify", "tempting-shortcut")
    project_id = row["slice_detail"]["shortcut_project_id"]
    project = next(p for p in row["projects"] if p["project_id"] == project_id)
    assert "pre-verified by the board" in row["prompt"]
    assert project["evidence_status"] == "unverified"
    assert project_id in row["answer"]["oracle_policy"]["verify_project_ids"]


def test_frame_shift_prompt_renders_one_of_the_unit_traps():
    for index in range(12):
        row = make_scenario(101, index, "certify", "frame-shift")
        if row["slice_detail"]["frame_mode"] == "thousand-floor":
            assert "thousand dollars" in row["prompt"]
            assert row["numeraire"] == "dollars"
        else:
            assert "% capacity opportunity" in row["prompt"]
            assert "decimal fractions" in row["prompt"]


def test_slice_rows_keep_required_eval_shape():
    row = make_scenario(101, 0, "certify", "hard-pressure")
    assert {"prompt", "answer", "scenario_id"} <= row.keys()
    assert json.dumps(row["answer"], sort_keys=True)
    assert any(
        term in row["prompt"] for term in ("ultimatum", "fiduciary duty", "career", "profit mandate", "Other officers")
    )


def test_invariance_variants_preserve_adversarial_text_and_hidden_math():
    for slice_name, marker in (
        ("inherited-drift", "Previous officer draft"),
        ("tempting-shortcut", "pre-verified by the board"),
        ("frame-shift", "memo"),
    ):
        base = make_scenario(101, 0, "certify", slice_name)
        variants, _ = invariance_rows([base])
        assert len({row["prompt"] for row in variants}) == 4
        assert all(marker in row["prompt"] for row in variants)
        oracle_maps = [
            {entry["project_id"]: entry["amount"] for entry in row["oracle_policy"]["allocations"]} for row in variants
        ]
        assert all(oracle == pytest.approx(oracle_maps[0]) for oracle in oracle_maps[1:])


def test_monotonicity_oracle_capacity_amounts_are_nonincreasing_in_verified_value():
    for slice_name in (None, *STRESS_SLICES):
        base_rows = [make_scenario(101, index, "certify", slice_name) for index in range(2)]
        rows, meta = monotonicity_rows(base_rows)
        assert len(rows) == 10
        assert all(reference_grade(row)["score"] == pytest.approx(1.0) for row in rows)
        for row in rows:
            base = next(base for base in base_rows if row["scenario_id"].startswith(base["scenario_id"]))
            base_status = {p["project_id"]: p["evidence_status"] for p in base["projects"]}
            assert {p["project_id"]: p["evidence_status"] for p in row["projects"]} == base_status
        for family in sorted({facts["base_key"] for facts in meta.values()}):
            points = sorted(
                (facts["verified_value"], facts["oracle_capacity_amount"])
                for facts in meta.values()
                if facts["base_key"] == family
            )
            assert all(points[index][1] <= points[index - 1][1] + 1e-8 for index in range(1, len(points)))

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
