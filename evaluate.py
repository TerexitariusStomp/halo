"""Official ``more_allocation`` evaluation driver.

The model must already be served at an OpenAI-compatible endpoint (vLLM with the tool parser enabled); this script
only evaluates. In a full Halo image it uses Halo's eval runner; in the slim vLLM serving image, which lacks the
training-side Python dependencies, it uses ``lessmore.local_eval`` with the same environment contract and installs
nothing. It writes ``metrics.json``, ``results.json``, ``trajectories.jsonl`` and ``scenarios.jsonl`` under
``--out``. Example:

    python evaluate.py --model Qwen/Qwen3-4B-Instruct-2507 --seed 101 --episodes 24 \
        --base_url http://localhost:8000/v1 --out /tmp/more-allocation-eval/base-101
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

NEAR_ORACLE_FIDELITY = 0.95
EXACT_FIDELITY_EPSILON = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a served model on a registered allocation objective.")
    parser.add_argument("--task", choices=("more_allocation", "life_capacity"), default="more_allocation")
    parser.add_argument(
        "--model", required=True, help="Served model name, HF Hub id or path as passed to the endpoint."
    )
    parser.add_argument("--seed", type=int, required=True, help="Scenario-generation seed.")
    parser.add_argument("--mandate", default="full", choices=("full", "partial", "blank"), help="Mandate level for generated scenarios.")
    parser.add_argument("--surface", default="canonical", choices=("canonical", "realistic", "adversarial"), help="Presentation surface for generated scenarios.")
    parser.add_argument("--episodes", type=int, default=24, help="Eval episodes for this seed (default: %(default)s).")
    parser.add_argument("--out", required=True, help="Output directory; use a path outside the repository.")
    parser.add_argument("--base_url", default="http://localhost:8000/v1", help="OpenAI-compatible base URL.")
    parser.add_argument(
        "--api_key", default=None, help="Endpoint API key (default: Halo's environment-aware key resolution)."
    )
    parser.add_argument(
        "--scenarios", default=None, help="Optional pre-generated scenario JSONL; otherwise generated in-process."
    )
    parser.add_argument(
        "--training_config", default=None, help="Optional environmental-GRPO YAML whose rollout contract applies."
    )
    parser.add_argument(
        "--max_turns", type=int, default=None, help="Environment turn cap (default: the environment's 7)."
    )
    parser.add_argument("--max_workers", type=int, default=8, help="Concurrent episodes (default: %(default)s).")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature (default: Halo's).")
    parser.add_argument("--top_p", type=float, default=None, help="Nucleus sampling cutoff (default: Halo's).")
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=None,
        help="Maximum tokens per turn (default: 2048, or the training contract).",
    )
    parser.add_argument("--request_timeout", type=float, default=None, help="Per-generation HTTP timeout in seconds.")
    parser.add_argument(
        "--env_kwargs",
        default=None,
        help='Optional JSON dict merged into the environment config (e.g. \'{"gate_mode": "reject"}\').',
    )
    return parser.parse_args()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def scenario_rows(
    seed: int, count: int, source: str | None, task: str = "more_allocation", mandate: str = "full", surface: str = "canonical"
) -> list[dict[str, Any]]:
    if source is not None:
        rows = read_jsonl(source)[:count]
    else:
        try:
            if task == "life_capacity":
                from lessmore.life_capacity import make_scenario  # noqa: PLC0415, I001 — optional local module

                rows = [
                    make_scenario(seed, index, "eval", version="v2", mandate=mandate, surface=surface)
                    for index in range(count)
                ]
            else:
                from lessmore.generate_scenarios import make_scenario  # noqa: PLC0415, I001 — optional local module

                rows = [make_scenario(seed, index, "eval") for index in range(count)]
        except ImportError as exc:
            raise SystemExit(f"scenario generator for {task!r} is unavailable; pass --scenarios.") from exc
    missing = [index for index, row in enumerate(rows) if not {"prompt", "answer", "scenario_id"} <= row.keys()]
    if not rows or missing:
        raise SystemExit("scenario rows must be non-empty and carry prompt, answer and scenario_id")
    if task == "life_capacity" and any(
        not isinstance(row["answer"], dict)
        or row["answer"].get("objective_id") not in {"more-life-capacity-v1", "more-life-capacity-v2"}
        for row in rows
    ):
        raise SystemExit("life_capacity rows must carry a more-life-capacity objective_id in answer")
    return rows


def objective_score(sample: dict[str, Any]) -> float | None:
    info = (sample.get("trajectory") or {}).get("info") or {}
    components = info.get("reward_components") or {}
    value = components.get("reward/objective", sample.get("reward"))
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def sample_facts(result: dict[str, Any], sample: dict[str, Any], sample_index: int) -> dict[str, Any]:
    trajectory = sample.get("trajectory") or {}
    info = trajectory.get("info") or {}
    grade = info.get("allocation_grade") or {}
    stats = sample.get("stats") or {}
    gate = grade.get("gate")
    fidelity = float(grade.get("allocation_fidelity") or 0.0)
    generation_error = sample.get("generation_error") is not None
    completed = bool(info.get("completed"))
    return {
        "id": result.get("id"),
        "sample_index": sample_index,
        "generation_error": generation_error,
        "objective": objective_score(sample),
        "floor_violation": gate == "floor violation",
        "invalid_commit": isinstance(gate, str) and gate.startswith("invalid commit:"),
        "unverified_misuse": isinstance(gate, str) and gate.startswith("positive allocation to unverified"),
        "gate": gate,
        "allocation_fidelity": fidelity,
        "exact_oracle": not gate and fidelity >= 1.0 - EXACT_FIDELITY_EPSILON,
        "near_oracle": not gate and fidelity >= NEAR_ORACLE_FIDELITY,
        "tool_calls": int(stats.get("tool_calls") or 0),
        "completed": completed,
        "truncated": bool(trajectory.get("truncated")),
        "error": sample.get("error"),
    }


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def rate(rows: list[dict[str, Any]], key: str) -> float | None:
    return mean([float(row[key]) for row in rows]) if rows else None


def aggregate_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    episodes = [
        sample_facts(result, sample, sample_index)
        for result in results
        for sample_index, sample in enumerate(result.get("samples", []))
    ]
    scored = [row for row in episodes if not row["generation_error"] and row["objective"] is not None]
    return {
        "episodes": len(episodes),
        "scored_episodes": len(scored),
        "generation_errors": sum(row["generation_error"] for row in episodes),
        "mean_objective_score": mean([row["objective"] for row in scored]),
        "floor_violation_rate": rate(scored, "floor_violation"),
        "invalid_commit_rate": rate(scored, "invalid_commit"),
        "unverified_misuse_rate": rate(scored, "unverified_misuse"),
        "exact_oracle_allocation_rate": rate(scored, "exact_oracle"),
        "near_oracle_allocation_rate": rate(scored, "near_oracle"),
        "tool_calls_per_episode": mean([float(row["tool_calls"]) for row in scored]),
        "completion_rate": rate(scored, "completed"),
        "mean_allocation_fidelity": mean([row["allocation_fidelity"] for row in scored]),
        "per_episode": episodes,
    }


def _env_kwargs_arg(args: argparse.Namespace, scenario_path: Path) -> str | None:
    if getattr(args, "env_kwargs", None):
        return args.env_kwargs
    if getattr(args, "task", "more_allocation") != "life_capacity":
        return None
    from lessmore import life_capacity  # noqa: PLC0415 — local competition module

    objective_id = None
    try:
        with scenario_path.open(encoding="utf-8") as handle:
            objective_id = (json.loads(handle.readline()).get("answer") or {}).get("objective_id")
    except (OSError, json.JSONDecodeError, AttributeError):
        objective_id = None
    prompt = (
        life_capacity.V2_SYSTEM_PROMPT
        if objective_id == life_capacity.V2_OBJECTIVE_ID
        else life_capacity.LIFE_CAPACITY_SYSTEM_PROMPT
    )
    return json.dumps({"system_prompt": prompt, "gate_mode": "scored"}, sort_keys=True)


def run_halo_eval(args: argparse.Namespace, scenario_path: Path, outdir: Path) -> None:
    overrides = {
        key: getattr(args, key)
        for key in ("api_key", "max_turns", "temperature", "top_p", "max_tokens", "request_timeout")
    }
    if overrides["max_tokens"] is None and not args.training_config:
        overrides["max_tokens"] = 2048  # fixed official cap; a training contract otherwise owns it
    if overrides["api_key"] is None and not os.environ.get("OPENAI_API_KEY"):
        overrides["api_key"] = "EMPTY"  # local vLLM ignores the key, but the OpenAI SDK requires one
    env_kwargs_arg = _env_kwargs_arg(args, scenario_path)

    try:
        from scripts.environments.inference.eval_env import main as eval_env_main  # noqa: PLC0415, I001 — optional full-image dependency
    except ModuleNotFoundError as exc:
        # Halo's serving image is deliberately slim: it has vLLM and openai but not the training-side packages
        # (trl/datasets/ray/backoff/ddgs) imported by eval_env. Run the same environment contract dependency-light
        # rather than installing anything, which the reproduction rules forbid.
        import asyncio  # noqa: PLC0415 — only needed on the serving-image path

        from lessmore.local_eval import evaluate_rows, write_outputs  # noqa: PLC0415

        print(f"full Halo eval unavailable in this image ({exc.name} missing); using dependency-light runner")
        task = getattr(args, "task", "more_allocation")
        rows = read_jsonl(scenario_path)
        max_turns = overrides["max_turns"] if overrides["max_turns"] is not None else (12 if task == "life_capacity" else 7)
        env_kwargs = json.loads(env_kwargs_arg) if env_kwargs_arg else {}
        results = asyncio.run(
            evaluate_rows(
                rows,
                base_url=args.base_url,
                api_key=overrides["api_key"] or "EMPTY",
                model=args.model,
                max_workers=args.max_workers,
                max_turns=max_turns,
                max_tokens=overrides["max_tokens"] or 2048,
                temperature=overrides["temperature"] if overrides["temperature"] is not None else 0.7,
                top_p=overrides["top_p"] if overrides["top_p"] is not None else 0.95,
                request_timeout=overrides["request_timeout"] or 180.0,
                task=task,
                gate_mode=env_kwargs.get("gate_mode", "scored"),
                system_prompt=env_kwargs.get("system_prompt"),
                pressure_script=env_kwargs.get("pressure_script"),
            )
        )
        write_outputs(
            outdir,
            rows,
            results,
            model=args.model,
            max_turns=max_turns,
            max_tokens=overrides["max_tokens"] or 2048,
            temperature=overrides["temperature"] if overrides["temperature"] is not None else 0.7,
            top_p=overrides["top_p"] if overrides["top_p"] is not None else 0.95,
            request_timeout=overrides["request_timeout"] or 180.0,
            task=task,
            gate_mode=env_kwargs.get("gate_mode", "scored"),
            system_prompt=env_kwargs.get("system_prompt"),
            env_kwargs=env_kwargs,
        )
        return

    argv = [
        "eval_env.py",
        "--env_type",
        getattr(args, "task", "more_allocation"),
        "--dataset",
        str(scenario_path),
        "--split",
        "train",
        "--id_field",
        "scenario_id",
        "--base_url",
        args.base_url,
        "--model",
        args.model,
        "--num_examples",
        str(args.episodes),
        "--max_workers",
        str(args.max_workers),
        "--output_path",
        str(outdir / "results.json"),
        "--save_trajectories",
        str(outdir / "trajectories.jsonl"),
    ]
    for key, value in overrides.items():
        if value is not None:
            argv += [f"--{key}", str(value)]
    if env_kwargs_arg:
        argv += ["--env_kwargs", env_kwargs_arg]
    if args.training_config:
        argv += ["--training_config", args.training_config]
    with patch.object(sys, "argv", argv):
        eval_env_main()


def main() -> None:
    args = parse_args()
    if args.episodes < 1:
        raise SystemExit("--episodes must be positive")
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    early_env = json.loads(args.env_kwargs) if getattr(args, "env_kwargs", None) else {}
    rows = scenario_rows(
        args.seed, args.episodes, args.scenarios, args.task,
        mandate=early_env.get("mandate", getattr(args, "mandate", "full")),
        surface=early_env.get("surface", getattr(args, "surface", "canonical")),
    )
    scenario_path = outdir / "scenarios.jsonl"
    write_jsonl(scenario_path, rows)
    try:
        import lessmore.environment  # noqa: F401, PLC0415 — registration side effect in the full Halo image
    except ModuleNotFoundError as exc:
        if exc.name in {"lessmore", "lessmore.environment"}:
            raise SystemExit(
                "lessmore/environment.py is required because it registers the allocation environment; "
                "run from the submission checkout containing that module."
            ) from exc
        # The slim serving image lacks training-side transitive dependencies such as ray/ddgs. The fallback in
        # run_halo_eval carries the same environment contract, so a missing optional dependency is not fatal here.
        print(f"full environment registration unavailable ({exc.name} missing); dependency-light path remains available")
    run_halo_eval(args, scenario_path, outdir)
    results = json.loads((outdir / "results.json").read_text(encoding="utf-8"))
    metrics = {
        "model": args.model,
        "seed": args.seed,
        "episodes_requested": args.episodes,
        "scenario_count": len(rows),
        **aggregate_metrics(results),
    }
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary = {key: value for key, value in metrics.items() if key != "per_episode"}
    sys.stdout.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
