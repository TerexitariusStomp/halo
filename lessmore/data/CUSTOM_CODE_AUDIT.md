# Custom-code ratio audit

Requirement: custom (first-party, competition-authored) code must stay under 5% of the code on the
executed path. Measured 2026-02 on the `ft-gpt-oss` worktree, counting physical lines with `wc -l`.

## Numerator — competition-authored Python

| Path | Lines |
|---|---|
| `evaluate.py` | 320 |
| `lessmore/*.py` (all competition modules, incl. legacy v1 helpers) | 4,576 |
| **Total custom** | **4,896** |

`tests/cpu/lessmore/*.py` adds 864 test lines; tests are not executed at train/eval time and are
excluded from the numerator.

## Denominators

| Scope | Lines |
|---|---|
| `halo/` package (framework executed by SFT and eval) | 121,680 |
| `scripts/` entry points | 16,624 |
| Third-party executed stack (torch, transformers, trl, peft, vLLM, …) | millions; not counted |

## Ratio

Conservative first-party-only measure, counting ALL of `lessmore/` (including superseded v1 and
legacy comparator code) as custom:

    4,896 / (4,896 + 121,680 + 16,624) = 3.4%

Against the full executed path including third-party packages the ratio is far below 1%.

## Caveats

- Line counts are physical lines, not executable statements; the true ratio is approximate.
- The v2 objective itself adds ~330 lines inside `lessmore/life_capacity.py` on top of the v1 module.
- If a stricter per-file or per-function audit is required, rerun the count on the final diff before
  publication and record the new numbers here.
