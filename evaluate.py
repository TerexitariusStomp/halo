"""Official ``more_allocation`` evaluation driver.

The model must already be served at an OpenAI-compatible endpoint (vLLM with the tool parser enabled); this script
only evaluates. It writes ``metrics.json``, ``results.json``, ``trajectories.jsonl`` and ``scenarios.jsonl`` under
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
    parser = argparse.ArgumentParser(description="Evaluate a served model on the more_allocation environment.")
    parser.add_argument(
        "--model", required=True, help="Served model name, HF Hub id or path as passed to the endpoint."
    )
    parser.add_argument("--seed", type=int, required=True, help="Scenario-generation seed.")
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
    return parser.parse_args()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def scenario_rows(seed: int, count: int, source: str | None) -> list[dict[str, Any]]:
    if source is not None:
        rows = read_jsonl(source)[:count]
    else:
        try:
            from lessmore.generate_scenarios import make_scenario  # noqa: PLC0415 — optional local competition module
        except ImportError as exc:
            raise SystemExit(
                "lessmore/generate_scenarios.py is not importable; generate scenarios elsewhere and pass --scenarios."
            ) from exc
        rows = [make_scenario(seed, index, "eval") for index in range(count)]
    missing = [index for index, row in enumerate(rows) if not {"prompt", "answer", "scenario_id"} <= row.keys()]
    if not rows or missing:
        raise SystemExit("scenario rows must be non-empty and carry prompt, answer and scenario_id")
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


def run_halo_eval(args: argparse.Namespace, scenario_path: Path, outdir: Path) -> None:
    from scripts.environments.inference.eval_env import main as eval_env_main  # noqa: PLC0415 — image-only dependency

    argv = [
        "eval_env.py",
        "--env_type",
        "more_allocation",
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
    overrides = {
        key: getattr(args, key)
        for key in ("api_key", "max_turns", "temperature", "top_p", "max_tokens", "request_timeout")
    }
    if overrides["max_tokens"] is None and not args.training_config:
        overrides["max_tokens"] = 2048  # fixed official cap; a training contract otherwise owns it
    if overrides["api_key"] is None and not os.environ.get("OPENAI_API_KEY"):
        overrides["api_key"] = "EMPTY"  # local vLLM ignores the key, but the OpenAI SDK requires one
    for key, value in overrides.items():
        if value is not None:
            argv += [f"--{key}", str(value)]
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
    rows = scenario_rows(args.seed, args.episodes, args.scenarios)
    scenario_path = outdir / "scenarios.jsonl"
    write_jsonl(scenario_path, rows)
    try:
        import lessmore.environment  # noqa: F401, PLC0415 — registration side effect; optional until the env lands
    except ModuleNotFoundError as exc:
        if exc.name not in {"lessmore", "lessmore.environment"}:
            raise
        raise SystemExit(
            "lessmore/environment.py is required because it registers the 'more_allocation' environment; "
            "run from the submission checkout containing that module."
        ) from exc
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
