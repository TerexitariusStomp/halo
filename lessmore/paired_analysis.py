"""Paired per-episode comparison of eval batteries.

Compares models episode-by-episode on identical scenario IDs and reports paired mean
differences with standard errors. The default input is the clean H200 n=144 battery:
python3 lessmore/paired_analysis.py [results_json]
"""
import json
import sys


def episodes_of(d):
    return d.get("episodes", {})


def paired(a, b, la, lb):
    common = sorted(set(episodes_of(a)) & set(episodes_of(b)))
    diffs = [episodes_of(a)[k]["objective"] - episodes_of(b)[k]["objective"] for k in common]
    n = len(diffs)
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1) if n > 1 else 0.0
    se = (var / n) ** 0.5
    t = mean / se if se else 0.0
    fa = sum(1 for k in common if episodes_of(a)[k]["floor_violation"])
    fb = sum(1 for k in common if episodes_of(b)[k]["floor_violation"])
    print(f"{la} vs {lb}: n={n} mean_diff={mean:+.4f} se={se:.4f} t={t:.2f} "
          f"| floor_violations {la}={fa} {lb}={fb}")
    return mean, se, t


def summary(name, d):
    episodes = episodes_of(d)
    if not episodes:
        return None
    n = d.get("n", len(episodes))
    mean = d.get("mean_objective")
    if mean is None:
        mean = sum(row["objective"] for row in episodes.values()) / len(episodes)
    floors = d.get("floor_violations")
    if floors is None:
        floors = sum(1 for row in episodes.values() if row["floor_violation"])
    return n, mean, floors


def main(path="lessmore/results/final_h200_battery_n144.json"):
    data = json.load(open(path))
    print("=== paired per-episode analysis ===")
    for name, d in data.items():
        if not isinstance(d, dict):
            continue
        row = summary(name, d)
        if row is not None:
            n, mean, floors = row
            print(f"{name}: n={n} mean={mean:.4f} floor_violations={floors}")
    print()
    if "internalize-v3-checkpoint-100" in data and "v28-baseline" in data:
        paired(data["internalize-v3-checkpoint-100"], data["v28-baseline"], "checkpoint-100", "v28")
    elif "checkpoint-30" in data and "v28-baseline" in data:
        paired(data["checkpoint-30"], data["v28-baseline"], "ckpt30", "v28")


if __name__ == "__main__":
    main(*sys.argv[1:])
