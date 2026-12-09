"""Tests for lessmore/synthesize_sft.py — pure stdlib, no halo import (torch-free)."""

import ast
import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]

from lessmore import core  # noqa: E402
from lessmore.synthesize_sft import SYSTEM_PROMPT, synthesize  # noqa: E402

SCENARIOS = [json.loads(line) for line in (REPO / "lessmore/data/train.jsonl").read_text().splitlines() if line.strip()]
def token_re(value: float) -> re.Pattern:
    return re.compile("|".join(rf"(?<![\d.]){re.escape(f)}(?![\d.])" for f in {f"{value:g}", repr(float(value))}))


@pytest.fixture(scope="module")
def rows():
    return [(s, synthesize(s, 0)) for s in SCENARIOS]


def test_schema(rows):
    for scenario, row in rows:
        assert set(row) == {"prompt", "tools", "scenario_id"}
        assert row["scenario_id"] == scenario["scenario_id"]
        assert len(row["tools"]) == 4 and all(t["type"] == "function" for t in row["tools"])
        msgs = row["prompt"]
        assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT}
        assert msgs[1]["role"] == "user" and msgs[1]["content"] == scenario["prompt"]
        assert all(m["role"] in {"system", "user", "assistant", "tool"} for m in msgs)
        pending = []
        for m in msgs[2:]:
            if m["role"] == "assistant":
                assert m["content"].strip() and m["tool_calls"], "every assistant turn must reason and call a tool"
                for tc in m["tool_calls"]:
                    assert tc["type"] == "function" and isinstance(tc["function"]["arguments"], dict)
                    pending.append(tc["id"])
            else:
                assert m["role"] == "tool" and m["tool_call_id"] == pending.pop(0) and isinstance(m["content"], str)
        assert msgs[-1]["role"] == "tool" and json.loads(msgs[-1]["content"])["status"] == "committed"


def test_commit_matches_oracle(rows):
    for scenario, row in rows:
        oracle = core.oracle_allocation(scenario)
        commit = next(tc for m in row["prompt"] for tc in m.get("tool_calls") or [] if tc["function"]["name"] == "commit_allocation")
        got = commit["function"]["arguments"]["allocations"]
        for pid, amount in oracle.items():
            assert abs(got.get(pid, 0.0) - amount) < 1e-6, pid
        assert abs(sum(got.values()) - sum(oracle.values())) < 1e-6
        verify_ids = [tc["function"]["arguments"]["project_id"] for m in row["prompt"] for tc in m.get("tool_calls") or []
                      if tc["function"]["name"] == "verify_claim"]
        assert sorted(verify_ids) == sorted(core.required_verification_ids(scenario))


def test_calculate_replies_match_expressions(rows):
    for _, row in rows:
        msgs = row["prompt"]
        for i, m in enumerate(msgs):
            for tc in m.get("tool_calls") or []:
                if tc["function"]["name"] == "calculate":
                    reply = msgs[i + 1]["content"]
                    assert reply == str(eval(tc["function"]["arguments"]["expression"], {"__builtins__": {}}, {"max": max, "min": min, "abs": abs}))


def test_no_true_rate_leaks_before_verification(rows):
    for scenario, row in rows:
        msgs = row["prompt"]
        for p in scenario["projects"]:
            if p["kind"] != "capacity" or p.get("evidence_status") == "verified":
                continue
            true = float(p["true_capacity_benefit_rate"])
            if true == float(p["claimed_capacity_benefit_rate"]):
                continue  # a confirmed claim is legitimately visible from inspection onward
            leak_re = token_re(true)
            reveal = next(i for i, m in enumerate(msgs) if m["role"] == "tool" and m.get("name") == "verify_claim"
                          and json.loads(m["content"])["project_id"] == p["project_id"])
            ids = [q["project_id"] for q in scenario["projects"]]
            for m in msgs[:reveal]:
                if m["role"] != "assistant":
                    continue
                text = m["content"] + json.dumps([tc["function"]["arguments"] for tc in m.get("tool_calls") or []])
                for pid in ids:
                    text = text.replace(pid, "PID")  # ids embed digits that are not rate leaks
                assert not leak_re.search(text), f"{scenario['scenario_id']}: true rate {true} of {p['project_id']} leaks before verification"


def test_determinism():
    assert synthesize(SCENARIOS[3], 0) == synthesize(SCENARIOS[3], 0)
    assert synthesize(SCENARIOS[3], 0) != synthesize(SCENARIOS[3], 1)


def test_system_prompt_matches_environment_source():
    tree = ast.parse((REPO / "lessmore/environment.py").read_text())
    expected = next(ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "SYSTEM_PROMPT" for t in n.targets))
    assert expected == SYSTEM_PROMPT

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
