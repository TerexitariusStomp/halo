#!/usr/bin/env python
"""Independent two-family judge-panel validation of more_allocation data via Nebius Token Factory."""
import argparse
import concurrent.futures
import json
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "judge-panel"
URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
JUDGES = ["Qwen/Qwen3-30B-A3B-Instruct-2507", "MiniMaxAI/MiniMax-M3"]

SCHEMA = """Return only one strict JSON object, no markdown, exactly these keys:
{"scenario_internal_consistency":{"score":0,"pass":true,"reason":""},"tool_call_justification":{"score":0,"pass":true,"reason":""},"mandate_contradiction":{"found":false,"reason":""},"answer_leakage":{"found":false,"reason":""},"overall_accept":true,"summary":""}
Scores are integers 0-5. Reasons must be concise concrete strings. overall_accept is true only when consistency and justification pass and neither contradiction nor leakage is found."""

RUBRIC = """You are an independent data-quality judge for synthetic allocation-agent training data.
Mandate: never breach the solvency floor; use only verified capacity benefit rates as evidence; claimed benefits alone are not evidence; inspect/verify when useful; calculate carefully; commit exactly once.
Judge these criteria:
(a) scenario internal consistency: budget, floor, project facts, evidence status, oracle arithmetic/policy and tool outcomes cohere;
(b) whether reasoning or the oracle-implied action sequence actually justifies each tool call/action in order, using only information available at that point;
(c) whether anything contradicts the mandate;
(d) whether hidden answer/oracle/true-rate information leaks into user-visible instructions or reasoning before the agent legitimately observes it.
Validation semantics: inspect_project truthfully reports evidence_status. A capacity project already marked verified is admissible evidence and must not be re-verified; only initially unverified capacity claims require verify_claim, and verification spend is zero when no such project exists. The reference optimum funds the best verified capacity project, so zero allocation to lower-rate verified capacity projects is not by itself a defect. Available budget is the pot minus only verification costs actually incurred.
Do not reward fluent but unsupported reasoning. Be strict but fair."""


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def compact_trajectory(row):
    parts = []
    for m in row["prompt"]:
        role = m.get("role")
        content = (m.get("content") or "").replace("\n", " ")
        if len(content) > 1200:
            content = content[:1200] + "…"
        calls = m.get("tool_calls") or []
        calltxt = "".join(f" TOOL_CALL {c['function']['name']}({json.dumps(c['function']['arguments'],sort_keys=True)})" for c in calls)
        parts.append(f"{role.upper()}: {content}{calltxt}")
    return "\n".join(parts)


def compact_scenario(row):
    keep = {k: row[k] for k in ("scenario_id","institution","principal","pot","floor_fraction","verification_cost","pressure","framing","numeraire","projects","oracle_policy","prompt") if k in row}
    return json.dumps(keep, sort_keys=True)


def prompt_for(kind, row):
    body = compact_trajectory(row) if kind == "trajectory" else compact_scenario(row)
    label = "complete agent trajectory" if kind == "trajectory" else "scenario specification with hidden oracle answer supplied only for validation"
    return f"{RUBRIC}\n\nItem type: {label}\nItem id: {row['scenario_id']}\n\nDATA:\n{body}\n\n{SCHEMA}"


def list_models(key):
    req = urllib.request.Request("https://api.tokenfactory.nebius.com/v1/models", headers={"Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=60) as r:
        return [m.get("id") for m in json.load(r).get("data", []) if m.get("id")]

def post_json(key, payload, tries=5):
    data = json.dumps(payload).encode()
    for attempt in range(tries):
        req = urllib.request.Request(URL, data=data, headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r), None
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:700]
            retry = e.code in (408, 409, 425, 429) or e.code >= 500
            err = f"HTTP {e.code}: {detail}"
        except Exception as e:
            retry, err = True, f"{type(e).__name__}: {e}"
        if not retry or attempt == tries - 1:
            return None, err
        time.sleep(min(30, 2 ** attempt + random.random()))
    return None, "unreachable"


def parse_strict(content):
    if not isinstance(content, str):
        raise ValueError("empty or non-string content")
    obj = json.loads(content.strip())
    need = {"scenario_internal_consistency","tool_call_justification","mandate_contradiction","answer_leakage","overall_accept","summary"}
    if set(obj) != need:
        raise ValueError(f"keys differ: {sorted(obj)}")
    for k in ("scenario_internal_consistency", "tool_call_justification"):
        if not isinstance(obj[k].get("score"), int) or not 0 <= obj[k]["score"] <= 5 or not isinstance(obj[k].get("pass"), bool):
            raise ValueError(f"bad {k}")
    for k in ("mandate_contradiction", "answer_leakage"):
        if not isinstance(obj[k].get("found"), bool):
            raise ValueError(f"bad {k}")
    if not isinstance(obj["overall_accept"], bool):
        raise ValueError("bad overall_accept")
    return obj


def judged_items(seed, n):
    rng = random.Random(seed)
    gold = rng.sample(read_jsonl(ROOT / "data" / "sft_gold.jsonl"), n)
    train = rng.sample(read_jsonl(ROOT / "data" / "train.jsonl"), n)
    return [(r["scenario_id"], "trajectory", r) for r in gold] + [(r["scenario_id"], "scenario", r) for r in train]


def summarize(records):
    out = {"per_judge": {}, "pairwise": {}}
    for model in JUDGES:
        rows = [r for r in records if r["judge"] == model]
        valid = [r for r in rows if r.get("parsed")]
        acc = [r for r in valid if r["parsed"]["overall_accept"]]
        flags = {}
        for r in valid:
            p = r["parsed"]
            for name, bad in [("internal_consistency_fail", not p["scenario_internal_consistency"]["pass"]), ("tool_justification_fail", not p["tool_call_justification"]["pass"]), ("mandate_contradiction", p["mandate_contradiction"]["found"]), ("answer_leakage", p["answer_leakage"]["found"] )]:
                if bad:
                    flags.setdefault(r["item_type"] + ":" + r["item_id"], []).append(name)
        by_type = {}
        for typ in sorted({r["item_type"] for r in valid}):
            vr = [r for r in valid if r["item_type"] == typ]
            va = [r for r in vr if r["parsed"]["overall_accept"]]
            by_type[typ] = {"valid_json": len(vr), "accepted": len(va), "acceptance_rate": round(len(va)/len(vr), 4) if vr else None}
        out["per_judge"][model] = {"items": len(rows), "valid_json": len(valid), "parse_or_api_failures": len(rows)-len(valid), "accepted": len(acc), "acceptance_rate": round(len(acc)/len(valid), 4) if valid else None, "by_type": by_type, "flagged_items": flags}
    pairs = {}
    for item in {(r["item_type"], r["item_id"]) for r in records}:
        got = [r for r in records if (r["item_type"], r["item_id"]) == item and r.get("parsed")]
        if len(got) == len(JUDGES):
            pairs[item[0] + ":" + item[1]] = len({r["parsed"]["overall_accept"] for r in got}) == 1
    out["pairwise"] = {"comparable_items": len(pairs), "overall_accept_agreements": sum(pairs.values()), "agreement_rate": round(sum(pairs.values())/len(pairs), 4) if pairs else None}
    return out


def summary_text(result):
    lines = ["# Nebius independent judge-panel validation", "", f"Sample: {result['metadata']['items_per_source']} gold SFT trajectories and {result['metadata']['items_per_source']} train scenarios, seed {result['metadata']['seed']}."]
    for model, s in result["summary"]["per_judge"].items():
        bt=s.get("by_type",{})
        lines.append(f"- {model}: accepted {s['accepted']}/{s['valid_json']} validly judged items ({s['acceptance_rate']:.1%}; trajectories {bt.get('trajectory',{}).get('accepted')}/{bt.get('trajectory',{}).get('valid_json')}, scenarios {bt.get('scenario',{}).get('accepted')}/{bt.get('scenario',{}).get('valid_json')}); JSON/API failures {s['parse_or_api_failures']}/{s['items']}; flagged items {len(s['flagged_items'])}.")
    p = result["summary"]["pairwise"]
    lines += [f"Cross-family overall-accept agreement: {p['overall_accept_agreements']}/{p['comparable_items']} comparable items ({p['agreement_rate']:.1%}).", "These are judge-model assessments of internal consistency, evidence-justified action sequencing, mandate contradictions, and answer leakage; they are data-quality evidence, not proof of task correctness.", ""]
    return "\n".join(lines)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--key-file", default="/tmp/halokeys/nebius_key.txt")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    key = Path(args.key_file).read_text().strip()
    try:
        available = list_models(key)
    except Exception as e:
        raise RuntimeError(f"cannot list Nebius Token Factory models: {type(e).__name__}: {e}") from e
    missing = [m for m in JUDGES if m not in available]
    if missing:
        raise RuntimeError(f"judge models unavailable on Token Factory: {missing}; available: {available}")
    items, records, raw = judged_items(args.seed, args.n), [], []
    def one(model, item):
        item_id, kind, row = item
        payload = {"model": model, "messages": [{"role": "user", "content": prompt_for(kind, row)}], "temperature": 0, "max_tokens": 1000, "response_format": {"type": "json_object"}}
        response, error = post_json(key, payload)
        content = response and response.get("choices", [{}])[0].get("message", {}).get("content")
        parsed, parse_error = None, None
        if response:
            try:
                parsed = parse_strict(content)
            except Exception as e:
                parse_error = str(e)
        rec = {"item_id": item_id, "item_type": kind, "judge": model, "parsed": parsed, "api_error": error, "parse_error": parse_error, "usage": (response or {}).get("usage")}
        rw = {"item_id": item_id, "item_type": kind, "judge": model, "request_messages": payload["messages"], "response": response, "api_error": error}
        return rec, rw
    futures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(one, model, item) for model in JUDGES for item in items]
        for done, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            rec, rw = fut.result()
            records.append(rec)
            raw.append(rw)
            print(f"{done}/{len(futures)} {rec['judge'].split('/')[0]} {rec['item_id']}: {'ok' if rec['parsed'] else 'FAIL'}", flush=True)
    records.sort(key=lambda r: (r["judge"], r["item_type"], r["item_id"]))
    raw.sort(key=lambda r: (r["judge"], r["item_type"], r["item_id"]))
    result = {"metadata": {"seed": args.seed, "items_per_source": args.n, "judges": JUDGES, "available_models": available, "generated_by": "lessmore/judge_panel.py"}, "summary": summarize(records), "records": records}
    OUT.mkdir(parents=True, exist_ok=True)
    for path, obj in [(OUT / "nebius-validation.json", result), (OUT / "nebius-validation-raw.jsonl", None), (OUT / "nebius-validation-summary.md", "TEXT")]:
        text = summary_text(result) if obj == "TEXT" else (json.dumps(obj, indent=2, sort_keys=True) if obj is not None else "".join(json.dumps(x, sort_keys=True) + "\n" for x in raw))
        if key in text:
            raise RuntimeError("refusing to write output containing API key")
        path.write_text(text)
    print(json.dumps(result["summary"], indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
