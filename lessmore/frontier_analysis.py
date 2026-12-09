"""Frontier reference comparison on the life-capacity battery, with pre-registered scoring variants.

Scoring rules (pre-registered before frontier runs were examined in detail):
- PRIMARY "fair-zero": every episode counts; episodes that end without a valid commit
  (length-capped, empty, errored, invalid overspend) score 0.0. Rationale: the task has a
  turn budget and a coupled verification budget; failing to produce a valid allocation within
  the rules is failing the task.
- SENSITIVITY "completed-only": mean over episodes with a non-None reward only. This inflates
  models that fail episodes for infrastructure reasons; reported for transparency.
- completion_rate and invalid_commit_rate are reported as their own metrics.

Usage: python3 lessmore/frontier_analysis.py <results_dir> [<results_dir> ...]
Each results_dir contains per-seed subdirectories s<seed>/results.json as produced by evaluate.py.
"""
import json
import sys
import glob
import os


def load_model_dir(d):
    """Return {seed: [(episode_id, reward_or_none, stats), ...]}."""
    out = {}
    for rf in sorted(glob.glob(os.path.join(d, "s*", "results.json"))):
        seed = os.path.basename(os.path.dirname(rf))
        rows = []
        for r in json.load(open(rf))[:24]:
            for sm in r["samples"][:1]:
                rows.append((r["id"], sm.get("reward"), sm.get("stats") or {}))
        out[seed] = rows
    return out


def analyze(name, d):
    all_rows = [row for rows in d.values() for row in rows]
    n = len(all_rows)
    if not n:
        print(f"{name}: no episodes")
        return
    rewards = [r for _, r, _ in all_rows]
    valid = [r for r in rewards if r is not None]
    fair_zero = sum(r or 0.0 for r in rewards) / n
    completed_only = sum(valid) / len(valid) if valid else float("nan")
    completion = len(valid) / n
    capped = sum(1 for _, r, st in all_rows if r is None and st.get("length_capped"))
    empty = sum(1 for _, r, st in all_rows if r is None and not st.get("completion_tokens"))
    zeros = sum(1 for r in valid if r == 0.0)
    print(f"{name}: n={n} fair-zero={fair_zero:.3f} completed-only={completed_only:.3f} "
          f"completion={completion:.2f} zeros-in-completed={zeros} length-capped={capped} api-empty={empty}")
    return {"fair_zero": fair_zero, "completed_only": completed_only, "completion": completion}


def main(*dirs):
    print("=== frontier reference analysis (pre-registered scoring variants) ===")
    results = {}
    for d in dirs:
        name = os.path.basename(d.rstrip("/"))
        r = analyze(name, load_model_dir(d))
        if r:
            results[name] = r
    return results


if __name__ == "__main__":
    main(*sys.argv[1:])
