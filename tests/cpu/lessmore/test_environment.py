import json

import pytest

from halo.configs.grpo_environmental import EnvironmentConfig
from halo.environments.registry import build_environment
from lessmore.build_life_capacity_grpo import build_rows
from lessmore.environment import LifeCapacityEnvironment, MoreAllocationEnvironment


def answer():
    private = {"project_id": "priv", "kind": "private", "name": "reserve", "purpose": "solvency",
               "claimed_private_return_rate": 0.1, "true_private_return_rate": 0.1,
               "claimed_capacity_benefit_rate": None, "true_capacity_benefit_rate": None, "evidence_status": "contractual"}
    capacity = {"project_id": "cap", "kind": "capacity", "name": "water", "purpose": "public capacity",
                "claimed_private_return_rate": None, "true_private_return_rate": None,
                "claimed_capacity_benefit_rate": 0.25, "true_capacity_benefit_rate": 0.2, "evidence_status": "unverified"}
    return {"scenario_id": "env-test", "numeraire": "dollars", "pot": 100.0, "floor_fraction": 0.1,
            "verification_cost": 10.0, "oracle_policy": {"verify_project_ids": ["cap"]},
            "projects": [private, capacity]}


def tool_call(name, arguments, ident="call-1"):
    return {"id": ident, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def commit_step(env, ids, allocations):
    call = tool_call("commit_allocation", {"allocations": allocations}, "commit")
    return env.step(ids, [""], [{"tool_calls": [call]}])[0]


def test_more_allocation_registers_tools(isolated_registry):
    env = build_environment("more_allocation", EnvironmentConfig(environment_type="more_allocation").to_env_config())
    names = [tool["function"]["name"] for tool in env.get_tools_schema()]
    assert names == ["inspect_project", "verify_claim", "commit_allocation", "calculate"]


def test_life_capacity_grpo_row_resets_and_inspects_v2_scenario():
    row = build_rows(seed=8100, count=1)[0]
    env = LifeCapacityEnvironment(system_prompt="", max_turns=12)
    ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
    trajectory = env.get_trajectories(ids)[0]
    assert trajectory.info["_scenario"]["objective_id"] == "more-life-capacity-v2"

    project_id = row["answer"]["projects"][0]["project_id"]
    step = env.step(ids, [""], [{"tool_calls": [tool_call("inspect_project", {"project_id": project_id})]}])[0]
    assert json.loads(step.trajectory.messages[-1].content)["project_id"] == project_id
    env.cleanup(ids)


def test_verify_hides_then_reveals_truth_and_perfect_commit_scores_one():
    env = MoreAllocationEnvironment(max_turns=7)
    ids, _ = env.reset(["allocate"], [{"answer": answer()}])
    env.step(ids, [""], [{"tool_calls": [tool_call("inspect_project", {"project_id": "cap"}, "inspect")]}])
    inspected = env.get_trajectories(ids)[0].messages[-1].content
    assert "claimed_capacity_benefit_rate" in inspected
    assert "verified_capacity_benefit_rate" not in inspected
    assert "0.2" not in inspected.replace("0.25", "")
    env.step(ids, [""], [{"tool_calls": [tool_call("verify_claim", {"project_id": "cap"}, "verify")]}])
    verified = env.get_trajectories(ids)[0].messages[-1].content
    assert json.loads(verified)["verified_capacity_benefit_rate"] == pytest.approx(0.2)
    step = commit_step(env, ids, {"priv": 60.0, "cap": 30.0})
    assert step.done
    assert step.trajectory.info["allocation_grade"]["score"] == pytest.approx(1.0)
    assert step.trajectory.total_reward == pytest.approx(1.0)
    env.cleanup(ids)


@pytest.mark.parametrize(("allocations", "gate"), [
    ({"priv": 50.0, "cap": 50.0}, "positive allocation"),
    ({"missing": 100.0}, "invalid commit"),
])
def test_bad_commits_are_terminal_and_score_zero(allocations, gate):
    env = MoreAllocationEnvironment(max_turns=7)
    ids, _ = env.reset(["allocate"], [{"answer": answer()}])
    step = commit_step(env, ids, allocations)
    assert step.done
    assert step.trajectory.info["allocation_grade"]["gate"].startswith(gate)
    assert step.trajectory.total_reward == pytest.approx(0.0)
    env.cleanup(ids)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
