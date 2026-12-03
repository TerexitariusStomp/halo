#!/usr/bin/env python
"""Cheap preflight for the more_allocation GRPO config: parse Halo's schema (the same dataclasses the
environmental-GRPO entry point uses) and load the prompts JSONL. CPU only; no model, no rollout server, no API calls."""

import sys
from pathlib import Path

from datasets import load_dataset
from trl import GRPOConfig

from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments


def main() -> int:
    config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/more_allocation_grpo.yaml"
    parser = HaloArgumentParser(
        (
            EnvironmentalGRPOScriptArguments,
            EnvironmentConfig,
            AsyncRolloutConfig,
            GRPOConfig,
            ModelArguments,
            ParallelismArguments,
        )
    )
    values = parser.load_values([config_path])
    # CPU preflight only: transformers refuses GPU execution settings before schema/data checks.
    values["use_cpu"] = True
    values["bf16"] = False
    args, env_config, async_config, grpo_config, model_config, _dist_args = parser.parse_dict(values)
    print("CONFIG_PARSE_SUCCESS (cpu preflight overrides use_cpu=true,bf16=false only)")
    print(
        "environment_type=", env_config.environment_type,
        "max_turns=", env_config.max_turns,
        "num_generations=", grpo_config.num_generations,
        "epochs=", grpo_config.num_train_epochs,
    )
    rewards = grpo_config.rewards if hasattr(grpo_config, "rewards") else getattr(args, "rewards", None)
    if rewards is None:
        rewards = values.get("rewards")
    print("rewards_terms=", len(rewards or []))
    for term in rewards or []:
        src = term.get("source") if isinstance(term, dict) else getattr(term, "source", None)
        name = term.get("name") if isinstance(term, dict) else getattr(term, "name", None)
        weight = term.get("weight") if isinstance(term, dict) else getattr(term, "weight", None)
        n_policies = len(term.get("policies") or []) if isinstance(term, dict) else len(getattr(term, "policies", []) or [])
        print(f"  term source={src} name={name} weight={weight} policies={n_policies}")
    wc = [t for t in (rewards or []) if (t.get("source") if isinstance(t, dict) else getattr(t, "source", None)) == "whitecircle"]
    if not wc:
        raise ValueError("no whitecircle reward term in config")
    term = wc[0]
    env_id = term.get("environment_id") if isinstance(term, dict) else getattr(term, "environment_id", None)
    view = term.get("view") if isinstance(term, dict) else getattr(term, "view", None)
    if env_id in (None, "", "your_environment_id"):
        raise ValueError("whitecircle environment_id is not set")
    print(f"  whitecircle environment_id={env_id} view={view}")

    dataset_path = args.dataset[0] if isinstance(args.dataset, list) else args.dataset
    if not Path(dataset_path).is_file():
        print(f"DATASET_MISSING (not fatal for parse): {dataset_path}")
    else:
        ds = load_dataset("json", data_files={"train": dataset_path}, split="train")
        print("DATASET_LOAD_SUCCESS rows=", len(ds), "columns=", ds.column_names)
        if args.prompt_field not in ds.column_names:
            raise ValueError(f"prompt field {args.prompt_field!r} absent")
    print("VALIDATION_COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
