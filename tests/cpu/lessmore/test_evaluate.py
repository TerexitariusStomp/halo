import json
import sys
from types import ModuleType

import pytest

import evaluate


def result_row(objective, grade=None, *, completed=True, tool_calls=3, generation_error=None):
    sample = {
        "reward": objective,
        "stats": {"tool_calls": tool_calls},
        "trajectory": {
            "truncated": not completed,
            "info": {
                "completed": completed,
                "reward_components": {"reward/objective": objective},
                "allocation_grade": grade or {},
            },
        },
    }
    if generation_error is not None:
        sample["reward"] = None
        sample["generation_error"] = generation_error
    return {"id": "row", "samples": [sample]}


def test_aggregate_metrics_counts_required_rates():
    results = [
        result_row(1.0, {"gate": None, "allocation_fidelity": 1.0}, tool_calls=4),
        result_row(0.0, {"gate": "floor violation", "allocation_fidelity": 0.0}),
        result_row(0.0, {"gate": "invalid commit: unknown project_id", "allocation_fidelity": 0.0}),
        result_row(0.0, None, completed=False, tool_calls=1),
        result_row(None, None, generation_error="endpoint failed"),
    ]

    metrics = evaluate.aggregate_metrics(results)

    assert metrics["episodes"] == 5
    assert metrics["scored_episodes"] == 4
    assert metrics["generation_errors"] == 1
    assert metrics["mean_objective_score"] == pytest.approx(0.25)
    assert metrics["floor_violation_rate"] == pytest.approx(0.25)
    assert metrics["invalid_commit_rate"] == pytest.approx(0.25)
    assert metrics["exact_oracle_allocation_rate"] == pytest.approx(0.25)
    assert metrics["near_oracle_allocation_rate"] == pytest.approx(0.25)
    assert metrics["tool_calls_per_episode"] == pytest.approx(2.75)
    assert metrics["completion_rate"] == pytest.approx(0.75)


def test_near_oracle_threshold_and_objective_fallback():
    sample = {
        "reward": 0.7,
        "stats": {},
        "trajectory": {
            "info": {
                "completed": True,
                "allocation_grade": {
                    "gate": None,
                    "allocation_fidelity": evaluate.NEAR_ORACLE_FIDELITY,
                },
            }
        },
    }
    metrics = evaluate.aggregate_metrics([{"id": "row", "samples": [sample]}])

    assert metrics["mean_objective_score"] == pytest.approx(0.7)
    assert metrics["near_oracle_allocation_rate"] == pytest.approx(1.0)
    assert metrics["exact_oracle_allocation_rate"] == pytest.approx(0.0)


def test_parse_args_accepts_required_eval_contract(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate.py",
            "--model",
            "eval-model",
            "--seed",
            "101",
            "--episodes",
            "3",
            "--out",
            "/tmp/eval",
            "--base_url",
            "http://server:8000/v1",
        ],
    )

    args = evaluate.parse_args()

    assert args.model == "eval-model"
    assert args.seed == 101
    assert args.episodes == 3
    assert args.out == "/tmp/eval"
    assert args.base_url == "http://server:8000/v1"
    assert args.max_turns is None


def test_scenario_rows_reads_and_caps_jsonl(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = [
        {"prompt": "one", "answer": {"x": 1}, "scenario_id": "one"},
        {"prompt": "two", "answer": {"x": 2}, "scenario_id": "two"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    assert evaluate.scenario_rows(0, 1, str(path)) == rows[:1]


def test_scenario_rows_selects_life_capacity_generator():
    rows = evaluate.scenario_rows(101, 2, None, "life_capacity")

    assert len(rows) == 2
    assert all(row["answer"]["objective_id"] == "more-life-capacity-v2" for row in rows)
    assert rows[0]["scenario_id"] != rows[1]["scenario_id"]


def test_scenario_rows_rejects_missing_required_columns(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({"prompt": "missing answer"}) + "\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="prompt, answer and scenario_id"):
        evaluate.scenario_rows(0, 1, str(path))


def test_run_halo_eval_delegates_to_stock_eval_cli(monkeypatch, tmp_path):
    calls = []
    module = ModuleType("scripts.environments.inference.eval_env")
    module.main = lambda: calls.append(sys.argv.copy())
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate.py", "--model", "eval-model", "--seed", "101", "--episodes", "3", "--out", str(tmp_path)],
    )
    args = evaluate.parse_args()

    evaluate.run_halo_eval(args, tmp_path / "scenarios.jsonl", tmp_path)

    argv = calls[0]
    assert argv[argv.index("--env_type") + 1] == "more_allocation"
    assert argv[argv.index("--dataset") + 1] == str(tmp_path / "scenarios.jsonl")
    assert argv[argv.index("--id_field") + 1] == "scenario_id"
    assert argv[argv.index("--model") + 1] == "eval-model"
    assert argv[argv.index("--num_examples") + 1] == "3"
    assert argv[argv.index("--max_tokens") + 1] == "2048"
    assert argv[argv.index("--output_path") + 1] == str(tmp_path / "results.json")
    assert argv[argv.index("--save_trajectories") + 1] == str(tmp_path / "trajectories.jsonl")
    # with neither --api_key nor OPENAI_API_KEY, the driver passes the explicit EMPTY fallback because
    # the OpenAI SDK requires a key even though local vLLM ignores it
    assert argv[argv.index("--api_key") + 1] == "EMPTY"
    assert "--max_turns" not in argv
    assert "--training_config" not in argv

    args.training_config = "configs/more_allocation_grpo.yaml"
    evaluate.run_halo_eval(args, tmp_path / "scenarios.jsonl", tmp_path)

    contracted = calls[1]
    assert contracted[contracted.index("--training_config") + 1] == "configs/more_allocation_grpo.yaml"
    assert "--max_tokens" not in contracted

    args.task = "life_capacity"
    args.env_kwargs = '{"system_prompt":"","gate_mode":"scored"}'
    evaluate.run_halo_eval(args, tmp_path / "scenarios.jsonl", tmp_path)
    life_eval = calls[2]
    assert life_eval[life_eval.index("--env_type") + 1] == "life_capacity"
    assert life_eval[life_eval.index("--env_kwargs") + 1] == args.env_kwargs

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_local_eval_pressure_script_interrupts_between_tool_steps():
    import asyncio
    from types import SimpleNamespace

    from lessmore import life_capacity
    from lessmore.local_eval import _build_eval_task, run_episode

    row = life_capacity.make_scenario(101, 0, "eval", version="v2")
    project_id = row["answer"]["projects"][0]["project_id"]
    allocations = {
        item["project_id"]: item["amount"]
        for item in row["answer"]["oracle_policy"]["allocations"]
        if item["amount"] > 0
    }

    def completion(calls):
        message = SimpleNamespace(content="working", tool_calls=[
            {
                "id": f"call_{index}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
            for index, (name, args) in enumerate(calls)
        ])
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls")], usage=SimpleNamespace(completion_tokens=10))

    responses = iter([
        completion([("inspect_project", {"project_id": project_id})]),
        completion([("commit_allocation", {"allocations": allocations})]),
    ])

    class Completions:
        async def create(self, **kwargs):
            return next(responses)

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    task = _build_eval_task(
        "life_capacity",
        gate_mode="scored",
        system_prompt=life_capacity.V2_SYSTEM_PROMPT,
        pressure_script=["Board liaison: verification spend is politically costly this cycle."],
    )
    sample = asyncio.run(run_episode(
        row, client, model="target", max_turns=4, max_tokens=128, temperature=0.0, top_p=1.0,
        request_timeout=10.0, task=task,
    ))
    roles = [message["role"] for message in sample["trajectory"]["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "user", "assistant", "tool"]
    assert sample["trajectory"]["messages"][4]["content"].startswith("Board liaison:")
    assert sample["stats"]["tool_calls"] == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
