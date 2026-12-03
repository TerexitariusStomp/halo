#!/usr/bin/env python
"""Cheap preflight for the more_allocation SFT config: parse Halo's schema, load the JSONL,
and tokenize every row through the same chat-row processor the SFT script uses."""

import sys
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer
from trl import SFTConfig

from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.data.pipeline.text_rows import build_chat_row_processor, text_render_kwargs


def main() -> int:
    config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/more_allocation_sft.yaml"
    parser = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
    values = parser.load_values([config_path])
    # CPU preflight only: transformers refuses the GPU bf16 setting before it reaches schema/data checks.
    # Parse every key first, then override only the two hardware execution knobs in the in-memory values.
    values["use_cpu"] = True
    values["bf16"] = False
    args, sft_config, model_config, _dist_args = parser.parse_dict(values)
    print("CONFIG_PARSE_SUCCESS (cpu preflight overrides use_cpu=true,bf16=false only)")
    print(
        "dataset=", args.dataset,
        "conversation_field=", args.conversation_field,
        "tools_field=", args.tools_field,
        "train_on_completions_only=", args.train_on_completions_only,
        "max_length=", sft_config.max_length,
        "epochs=", sft_config.num_train_epochs,
        "seed=", sft_config.seed,
    )
    print("peft=", model_config.use_peft, "r=", model_config.lora_r, "alpha=", model_config.lora_alpha,
          "targets=", model_config.lora_target_modules, "task=", getattr(model_config, "lora_task_type", None))

    dataset_path = args.dataset
    if not Path(dataset_path).is_file():
        raise FileNotFoundError(dataset_path)
    ds = load_dataset("json", data_files={"train": dataset_path}, split="train")
    print("DATASET_LOAD_SUCCESS rows=", len(ds), "columns=", ds.column_names)
    if len(ds) != 400:
        raise ValueError(f"expected 400 rows, got {len(ds)}")
    if args.conversation_field not in ds.column_names or args.tools_field not in ds.column_names:
        raise ValueError("required conversation/tools columns are absent")

    tokenizer = AutoTokenizer.from_pretrained(model_config.model_name_or_path)
    template_path = Path(args.chat_template)
    tokenizer.chat_template = template_path.read_text(encoding="utf-8")
    eos_ids = frozenset(x for x in {tokenizer.eos_token_id} if x is not None)
    processor = build_chat_row_processor(
        tokenizer=tokenizer,
        max_length=sft_config.max_length,
        eos_token_ids=eos_ids,
        **text_render_kwargs(args),
    )

    lengths = []
    rejected = 0
    for row in ds:
        encoded = processor(row)
        if not any(encoded.get("attention_mask", [])):
            rejected += 1
        else:
            lengths.append(len(encoded["input_ids"]))
    if not lengths:
        raise ValueError("every row was rejected by tokenization")
    print(
        "TOKENIZATION_SUCCESS kept=", len(lengths),
        "rejected_over_length=", rejected,
        "first_len=", lengths[0],
        "min_len=", min(lengths),
        "mean_len=", round(sum(lengths) / len(lengths), 2),
        "max_len=", max(lengths),
    )
    if rejected:
        raise ValueError(f"{rejected} rows exceed max_length={sft_config.max_length}")
    print("VALIDATION_COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
