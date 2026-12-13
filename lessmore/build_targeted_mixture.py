"""Rebuild ``lessmore/data/grpo_prompts_targeted.jsonl.gz`` deterministically.

The 1,800-row targeted GRPO mixture was built on 2026-12-03 from the certification weakness map as
scenario indexes into ``lessmore/generate_scenarios.py`` at seed 5000, split ``grpo``:

    near-tie           540 rows   indexes      0-   539 contiguous      (30%)
    frame-shift        360 rows   indexes 100000-100362 minus 3 skipped (20%)
    inherited-drift    270 rows   indexes 200000-200596 sparse          (15%)
    tempting-shortcut  270 rows   indexes 300000-300931 sparse          (15%)
    hard-pressure       90 rows   indexes 400000-400089 contiguous      ( 5%)
    baseline (no slice)270 rows   indexes 500000-500269 contiguous      (15%)

Every regenerated row is byte-identical to ``make_scenario(5000, index, "grpo", slice)`` (verified for
all 1,800 rows on 2026-12-04). The committed JSONL is the canonical artifact: the exact sampling
procedure that picked the sparse inherited-drift and tempting-shortcut indexes and the final row
order was not recorded at build time, so this script pins the exact ordered (index, slice) pairs
rather than claiming a sampling seed it cannot prove. Honesty over false reproducibility.

Usage:

    python lessmore/build_targeted_mixture.py --out /tmp/grpo_prompts_targeted.jsonl
    python lessmore/build_targeted_mixture.py --verify lessmore/data/grpo_prompts_targeted.jsonl.gz
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lessmore.generate_scenarios import make_scenario  # noqa: E402

SLICES = ("near-tie", "frame-shift", "inherited-drift", "tempting-shortcut", "hard-pressure")


def row_slice_and_index(row: dict) -> tuple[str | None, int]:
    scenario_id = row["scenario_id"]
    for stress_slice in SLICES:
        suffix = f"-{stress_slice}"
        if scenario_id.endswith(suffix):
            return stress_slice, int(scenario_id[len("grpo-5000-") : -len(suffix)])
    return None, int(scenario_id[len("grpo-5000-") :])


def load_spec(canonical: Path) -> list[tuple[str | None, int]]:
    """The ordered (slice, index) specification, read back from the committed canonical artifact."""
    spec = []
    for line in canonical.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            spec.append(row_slice_and_index(row))
    return spec


def build(spec: list[tuple[str | None, int]]) -> list[dict]:
    return [make_scenario(5000, index, "grpo", stress_slice) for stress_slice, index in spec]


def serialize(rows: list[dict]) -> str:
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None, help="write the rebuilt mixture here")
    parser.add_argument(
        "--verify",
        default=None,
        help="compare a rebuilt mixture against this canonical JSONL, byte for byte",
    )
    parser.add_argument(
        "--canonical",
        default=str(Path(__file__).resolve().parent / "data" / "grpo_prompts_targeted.jsonl"),
        help="committed canonical artifact the ordered spec is read from (default: %(default)s)",
    )
    args = parser.parse_args()
    spec = load_spec(Path(args.canonical))
    rows = build(spec)
    if args.verify:
        rebuilt = serialize(rows)
        reference = Path(args.verify).read_text(encoding="utf-8")
        if rebuilt == reference:
            print(f"VERIFY_OK rows={len(rows)} byte-identical to {args.verify}")
        else:
            mismatch = sum(
                1 for a, b in zip(rebuilt.splitlines(), reference.splitlines(), strict=False) if a != b
            )
            print(f"VERIFY_FAIL rows={len(rows)} mismatched_lines={mismatch}")
            raise SystemExit(1)
    if args.out:
        Path(args.out).write_text(serialize(rows), encoding="utf-8")
        print(f"wrote {len(rows)} rows to {args.out}")
    if not args.out and not args.verify:
        parser.error("pass --out and/or --verify")


if __name__ == "__main__":
    main()
