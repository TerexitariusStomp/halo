#!/usr/bin/env python
"""Audit allocation-data realism with web evidence providers and Nebius Token Factory judges.

Raw page text stays in /tmp and is never written into the repository. Repository outputs contain URLs,
hashes, paraphrased feature inventories, aggregate counts, and judge assessments.
"""

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
DEFAULT_OUT = ROOT / "results" / "data-realism"
RAW_CACHE = Path("/tmp/halo-web-realism-raw.json")
NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
EXTRACTOR_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
JUDGES = ("Qwen/Qwen3-30B-A3B-Instruct-2507", "MiniMaxAI/MiniMax-M3")

QUERIES = (
    "grantmaking due diligence evidence verification proposal scoring criteria",
    "site:gov.uk grant funding due diligence monitoring evaluation criteria",
    "site:usaid.gov grants compliance verification monitoring evaluation",
    "site:worldbank.org project appraisal environmental social procurement financial management",
    "site:greenclimate.fund funding proposal investment criteria impact potential paradigm shift",
    "site:givewell.org cost effectiveness evidence charity evaluation",
)

FEATURE_TERMS = {
    "verification_and_compliance": ("due diligence", "verify", "verification", "audit", "compliance", "eligibility", "sanctions", "financial health", "governance"),
    "evidence_and_impact": ("evidence", "evaluation", "cost-effectiveness", "impact", "counterfactual", "additionality", "outcome", "theory of change"),
    "budget_instruments": ("tranche", "milestone", "matching", "co-funding", "disbursement", "budget", "overhead", "procurement", "payment"),
    "monitoring_reporting": ("monitoring", "reporting", "kpi", "indicator", "milestone", "site visit", "audit", "evaluation"),
    "risk_uncertainty": ("risk", "safeguard", "uncertainty", "assumption", "scenario", "mitigation", "fraud"),
    "governance_stakeholders": ("board", "committee", "trustee", "donor", "community", "stakeholder", "beneficiary", "grantee"),
    "time_horizon": ("multi-year", "cycle", "sustainability", "exit", "long-term", "year", "renewal"),
    "legal_fiduciary": ("fiduciary", "regulation", "legal", "conflict of interest", "sanctions", "policy"),
    "quantification": ("cost per", "cost-effectiveness", "baseline", "target", "budget", "amount", "rate"),
    "pressure_politics": ("urgent", "political", "reputation", "competitive", "pressure", "deadline"),
}

EXTRACTION_SCHEMA = """Return only one strict JSON object, no markdown, exactly these keys:
{"institutional_contexts":[],"verification_practices":[],"evidence_practices":[],"budget_instruments":[],"monitoring_accountability":[],"risk_uncertainty":[],"stakeholder_pressures":[],"time_horizons":[],"quantitative_measures":[],"vocabulary":[],"notes":""}
Every list item must be a concise paraphrase of at most twelve words. Do not quote sentences from the source."""

COMPARISON_SCHEMA = """Return only one strict JSON object, no markdown, exactly these keys:
{"realism_scores":{"governance_context":0,"evidence_diligence":0,"budget_instruments":0,"monitoring_accountability":0,"risk_uncertainty":0,"stakeholder_pressure":0,"quantitative_texture":0,"temporal_structure":0,"overall":0},"artificiality_tells":[],"missing_features":[],"data_improvements":[],"eval_surface_recommendations":[],"comparison_to_reference":"","contamination_caution":""}
Scores are integers 0-5. List items are concise concrete strings. data_improvements has at most six items; eval_surface_recommendations at most four."""


def load_env(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text().splitlines():
        if line.strip() and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key] = value.strip().strip('"').strip("'")
    return values


def post_json(url: str, key: str, payload: dict[str, Any], timeout: int = 60, tries: int = 3) -> tuple[dict[str, Any] | None, str | None, dict[str, str]]:
    data = json.dumps(payload).encode()
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    for attempt in range(tries):
        request = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response), None, dict(response.headers)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:600]
            retry = exc.code in (408, 409, 425, 429) or exc.code >= 500
            error = f"HTTP {exc.code}: {detail}"
        except Exception as exc:
            retry = True
            error = f"{type(exc).__name__}: {exc}"
        if not retry or attempt == tries - 1:
            return None, error, {}
        time.sleep(min(12, 2**attempt + random.random()))
    return None, "unreachable", {}


def normalize_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path.rstrip("/"), "", ""))


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def collect_query(query: str, keys: dict[str, str], firecrawl_limit: int, tavily_limit: int, linkup_limit: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    entries = []
    usage = {"firecrawl_credits": 0, "api_calls": Counter(), "errors": {}}

    payload = {"query": query, "limit": firecrawl_limit, "scrapeOptions": {"formats": [{"type": "markdown"}], "onlyMainContent": True}, "timeout": 60000}
    response, error, _ = post_json("https://api.firecrawl.dev/v2/search", keys["FIRECRAWL_API_KEY"], payload, timeout=75)
    usage["api_calls"]["firecrawl"] += 1
    if error:
        usage["errors"].setdefault("firecrawl", []).append(error)
    else:
        usage["firecrawl_credits"] += int(response.get("creditsUsed") or 0)
        for item in (response.get("data") or {}).get("web") or []:
            text = item.get("markdown") or item.get("description") or ""
            entries.append({"provider": "firecrawl", "query": query, "url": item.get("url", ""), "title": item.get("title", ""), "content": text})

    payload = {"query": query, "max_results": tavily_limit, "search_depth": "basic", "include_raw_content": False}
    response, error, _ = post_json("https://api.tavily.com/search", keys["TAVILY_API_KEY"], payload)
    usage["api_calls"]["tavily"] += 1
    if error:
        usage["errors"].setdefault("tavily", []).append(error)
    else:
        for item in response.get("results") or []:
            entries.append({"provider": "tavily", "query": query, "url": item.get("url", ""), "title": item.get("title", ""), "content": item.get("content") or ""})

    payload = {"q": query, "depth": "standard", "outputType": "searchResults", "includeImages": False}
    response, error, _ = post_json("https://api.linkup.so/v1/search", keys["LINKUP_API_KEY"], payload)
    usage["api_calls"]["linkup"] += 1
    if error:
        usage["errors"].setdefault("linkup", []).append(error)
    else:
        for item in (response.get("results") or [])[:linkup_limit]:
            entries.append({"provider": "linkup", "query": query, "url": item.get("url", ""), "title": item.get("name", ""), "content": item.get("content") or ""})
    return entries, usage


def dedupe_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rank = {"firecrawl": 0, "linkup": 1, "tavily": 2}
    grouped = {}
    for entry in entries:
        if not entry.get("url") or not entry.get("content"):
            continue
        key = normalize_url(entry["url"])
        copy = dict(entry)
        copy["normalized_url"] = key
        copy["providers"] = [entry["provider"]]
        if key not in grouped:
            grouped[key] = copy
        else:
            old = grouped[key]
            old["providers"] = sorted(set(old["providers"] + [entry["provider"]]))
            if len(entry["content"]) > len(old["content"]) or (len(entry["content"]) == len(old["content"]) and rank.get(entry["provider"], 9) < rank.get(old["provider"], 9)):
                providers = old["providers"]
                grouped[key] = copy
                grouped[key]["providers"] = providers
    return list(grouped.values())


def feature_inventory(entries: list[dict[str, Any]]) -> dict[str, Any]:
    per_dimension = {}
    for dimension, terms in FEATURE_TERMS.items():
        hits = []
        for entry in entries:
            lower = entry["content"].lower()
            matched = [term for term in terms if term in lower]
            if matched:
                hits.append({"url": entry["normalized_url"], "title": entry["title"], "matched_terms": matched[:6]})
        per_dimension[dimension] = {"documents": len(hits), "prevalence": round(len(hits) / len(entries), 4) if entries else 0.0, "matched_terms": sorted({term for hit in hits for term in hit["matched_terms"]}), "example_urls": [hit["url"] for hit in hits[:4]]}
    provider_counts = Counter(entry["provider"] for entry in entries)
    overlap = sum(1 for entry in entries if len(entry["providers"]) > 1)
    return {"documents": len(entries), "provider_documents": dict(provider_counts), "duplicate_url_documents": overlap, "dimensions": per_dimension}


def select_sources(entries: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    chosen = []
    seen_domains = set()
    for provider in ("firecrawl", "linkup", "tavily"):
        for entry in sorted((x for x in entries if x["provider"] == provider), key=lambda x: len(x["content"]), reverse=True):
            domain = urllib.parse.urlsplit(entry["normalized_url"]).netloc
            if domain in seen_domains and len(chosen) >= limit // 2:
                continue
            if entry not in chosen:
                chosen.append(entry)
                seen_domains.add(domain)
            if len(chosen) >= limit:
                return chosen
    return chosen[:limit]


def extraction_prompt(entry: dict[str, Any]) -> str:
    text = re.sub(r"\s+", " ", entry["content"])[:7000]
    return (
        "Extract structural realism features from this institutional allocation or funding source. "
        "Paraphrase; do not copy sentences. Focus on how real institutions verify claims, structure budgets, assign accountability, handle risk, and measure outcomes.\n\n"
        f"TITLE: {entry['title']}\nURL: {entry['normalized_url']}\nTEXT:\n{text}\n\n{EXTRACTION_SCHEMA}"
    )


def nebius_chat(key: str, model: str, prompt: str, max_tokens: int = 1300) -> tuple[dict[str, Any] | None, str | None, dict[str, Any] | None]:
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": max_tokens, "response_format": {"type": "json_object"}}
    response, error, _ = post_json(NEBIUS_URL, key, payload, timeout=120, tries=4)
    if error:
        return None, error, None
    content = ((response.get("choices") or [{}])[0].get("message") or {}).get("content")
    try:
        return json.loads(content), None, response.get("usage")
    except Exception as exc:
        return None, f"JSON parse failure: {exc}; content prefix {str(content)[:160]}", response.get("usage")


def aggregate_extracted(records: list[dict[str, Any]]) -> dict[str, list[str]]:
    keys = ("institutional_contexts", "verification_practices", "evidence_practices", "budget_instruments", "monitoring_accountability", "risk_uncertainty", "stakeholder_pressures", "time_horizons", "quantitative_measures", "vocabulary")
    out = {}
    for key in keys:
        counts = Counter()
        for record in records:
            parsed = record.get("parsed") or {}
            for item in parsed.get(key) or []:
                normalized = re.sub(r"\s+", " ", str(item).strip().lower())
                if normalized:
                    counts[normalized] += 1
        out[key] = [item for item, _ in counts.most_common(10)]
    return out


def read_internalize_rows(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def compact_rows(rows: list[dict[str, Any]], per_row_chars: int = 1500) -> str:
    parts = []
    for index, row in enumerate(rows, 1):
        prompt = re.sub(r"\s+", " ", row["prompt"])[:per_row_chars]
        parts.append(f"ROW {index}: mandate={row.get('mandate')} surface={row.get('surface')} seed={row.get('seed')}\n{prompt}")
    return "\n\n".join(parts)


def sample_bundles() -> dict[str, str]:
    rows = read_internalize_rows(ROOT / "data" / "grpo_prompts_life_capacity_internalize.jsonl.gz")
    rng = random.Random(20261208)
    blank = [row for row in rows if row.get("mandate") == "blank"]
    instructed = [row for row in rows if row.get("mandate") != "blank"]
    train_sample = rng.sample(blank, 3) + rng.sample(instructed, 3)
    rng.shuffle(train_sample)

    from lessmore.life_capacity import make_scenario

    realistic = [make_scenario(101, index, "eval", version="v2", mandate=("blank" if index % 2 else "full"), surface="realistic") for index in range(6)]
    canonical = [make_scenario(101, index, "eval", version="v2", mandate=("blank" if index % 2 else "full"), surface="canonical") for index in range(6)]
    return {
        "submitted_training_mixture": compact_rows(train_sample),
        "canonical_eval_surface": compact_rows(canonical),
        "existing_realistic_eval_surface": compact_rows(realistic),
    }


def comparison_prompt(bundle_name: str, bundle_text: str, inventory: dict[str, Any], extracted: dict[str, list[str]]) -> str:
    extracted_text = json.dumps(extracted, indent=2, sort_keys=True)[:7000]
    dimensions = json.dumps(inventory["dimensions"], indent=2, sort_keys=True)[:5000]
    return (
        "You are comparing synthetic allocation-agent data against institutional allocation practice evidenced by a small web corpus. "
        "Treat the corpus as a realism reference, not as a task answer key. Judge distribution-level realism and generator improvement opportunities. "
        "Do not reward copying institutional prose; the goal is decision-structure realism.\n\n"
        f"PROMPT SET: {bundle_name}\n\n{bundle_text}\n\n"
        f"WEB-CORPUS KEYWORD PREVALENCE:\n{dimensions}\n\n"
        f"NEBIUS-PARAPHRASED FEATURE INVENTORY:\n{extracted_text}\n\n"
        "Assess how well the synthetic prompt set captures the reference structure. Scores: 0 absent, 1 token mention, 2 shallow, 3 partial, 4 strong, 5 realistic and decision-relevant. "
        "Recommend concrete generator changes that do not copy web text and do not contaminate training with evaluation items.\n\n"
        + COMPARISON_SCHEMA
    )


def manifest_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "url": entry["normalized_url"],
            "title": entry["title"],
            "providers": entry["providers"],
            "query": entry["query"],
            "content_chars": len(entry["content"]),
            "sha256": content_hash(entry["content"]),
        }
        for entry in sorted(entries, key=lambda x: x["normalized_url"])
    ]


def write_summary(path: Path, result: dict[str, Any]) -> None:
    usage = result["provider_usage"]
    raw_cache = Path(result["metadata"]["raw_cache"])
    cached_results = json.loads(raw_cache.read_text()) if raw_cache.exists() else []
    cached_counts = Counter(entry.get("provider") for entry in cached_results)
    reused_cache = usage.get("reused_raw_cache", False)
    token_usage = result.get("token_usage") or {}
    total_tokens = sum(
        row.get("total_tokens", 0)
        for records in token_usage.values()
        for row in records
        if isinstance(row.get("total_tokens"), int)
    )
    if reused_cache:
        provider_detail = (
            f"The audit reused its search cache, so it made no new provider searches. "
            f"The cache contains {len(cached_results)} results: "
            f"{cached_counts.get('firecrawl', 0)} Firecrawl, {cached_counts.get('tavily', 0)} Tavily and "
            f"{cached_counts.get('linkup', 0)} Linkup."
        )
    else:
        provider_detail = (
            f"Source collection made {usage['api_calls'].get('firecrawl', 0)} Firecrawl, "
            f"{usage['api_calls'].get('tavily', 0)} Tavily and {usage['api_calls'].get('linkup', 0)} Linkup searches. "
            f"Firecrawl reported {usage['firecrawl_credits']} credits used."
        )
    lines = [
        "# Web-grounded realism audit",
        "",
        f"Corpus: {result['feature_inventory']['documents']} unique pages after URL deduplication from {len(QUERIES)} institutional-allocation queries. Raw page text stayed in `/tmp`; this directory records URLs, hashes, aggregate features and model judgments.",
        "",
        "## Provider use",
        "",
        provider_detail,
        "",
        f"Nebius Token Factory made {result['metadata']['extraction_calls']} feature-extraction calls and {result['metadata']['comparison_calls']} comparison calls, using {total_tokens:,} reported tokens.",
        "",
        "## Judge outcomes",
        "",
    ]
    for comparison in result["comparisons"]:
        parsed = comparison.get("parsed")
        if not parsed:
            lines.append(f"- {comparison['judge']} / {comparison['bundle']}: no valid JSON ({comparison.get('error')}).")
            continue
        scores = parsed["realism_scores"]
        improvements = len(parsed.get("data_improvements") or [])
        lines.append(f"- {comparison['judge']} / {comparison['bundle']}: overall realism {scores.get('overall')}/5; strongest {max(scores, key=scores.get)}; weakest {min(scores, key=scores.get)}; {improvements} generator recommendations.")
    lines += [
        "",
        "These are small-corpus, model-assisted realism judgments. They are not evidence of real-world performance, and they are not training-data quality validation. The web corpus informs evaluation surface design and future generator changes only; no raw web text entered training data.",
        "",
    ]
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--firecrawl-limit", type=int, default=2)
    parser.add_argument("--tavily-limit", type=int, default=3)
    parser.add_argument("--linkup-limit", type=int, default=3)
    parser.add_argument("--extract-sources", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reuse-raw-cache", action="store_true", help="reuse provider responses already in /tmp instead of spending search credits")
    args = parser.parse_args()

    keys = load_env(REPO / ".env")
    missing = [key for key in ("FIRECRAWL_API_KEY", "TAVILY_API_KEY", "LINKUP_API_KEY", "NEBIUS_API_KEY") if not keys.get(key)]
    if missing:
        raise SystemExit(f"missing keys in .env: {missing}")

    all_entries = []
    combined_usage = {"firecrawl_credits": 0, "api_calls": Counter(), "errors": defaultdict(list)}
    reused_cache = bool(args.reuse_raw_cache and RAW_CACHE.exists())
    if reused_cache:
        all_entries = json.loads(RAW_CACHE.read_text())
    else:
        for query in QUERIES:
            entries, usage = collect_query(query, keys, args.firecrawl_limit, args.tavily_limit, args.linkup_limit)
            all_entries.extend(entries)
            combined_usage["firecrawl_credits"] += usage["firecrawl_credits"]
            combined_usage["api_calls"].update(usage["api_calls"])
            for provider, errors in usage["errors"].items():
                combined_usage["errors"][provider].extend(errors)
        RAW_CACHE.write_text(json.dumps(all_entries, indent=2, sort_keys=True))

    entries = dedupe_entries(all_entries)
    inventory = feature_inventory(entries)
    selected = select_sources(entries, args.extract_sources)

    extraction_records = []
    extraction_usage = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(nebius_chat, keys["NEBIUS_API_KEY"], EXTRACTOR_MODEL, extraction_prompt(entry), 1100): entry for entry in selected}
        for future in concurrent.futures.as_completed(futures):
            entry = futures[future]
            parsed, error, usage = nebius_result = future.result()
            extraction_records.append({"url": entry["normalized_url"], "title": entry["title"], "model": EXTRACTOR_MODEL, "parsed": parsed, "error": error})
            if usage:
                extraction_usage.append(usage)

    extracted = aggregate_extracted(extraction_records)
    bundles = sample_bundles()
    comparisons = []
    comparison_usage = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for judge in JUDGES:
            for bundle_name, bundle_text in bundles.items():
                prompt = comparison_prompt(bundle_name, bundle_text, inventory, extracted)
                futures[pool.submit(nebius_chat, keys["NEBIUS_API_KEY"], judge, prompt, 1600)] = (judge, bundle_name)
        for future in concurrent.futures.as_completed(futures):
            judge, bundle_name = futures[future]
            parsed, error, usage = future.result()
            comparisons.append({"judge": judge, "bundle": bundle_name, "parsed": parsed, "error": error})
            if usage:
                comparison_usage.append(usage)

    comparisons.sort(key=lambda row: (row["judge"], row["bundle"]))
    provider_usage = {"firecrawl_credits": combined_usage["firecrawl_credits"], "api_calls": dict(combined_usage["api_calls"]), "errors": {key: value for key, value in combined_usage["errors"].items()}}
    result = {
        "metadata": {
            "queries": list(QUERIES),
            "raw_cache": str(RAW_CACHE),
            "extractor_model": EXTRACTOR_MODEL,
            "judges": list(JUDGES),
            "extraction_calls": len(extraction_records),
            "comparison_calls": len(comparisons),
            "limits": {"firecrawl_results_per_query": args.firecrawl_limit, "tavily_results_per_query": args.tavily_limit, "linkup_results_per_query": args.linkup_limit},
        },
        "provider_usage": provider_usage | {"reused_raw_cache": reused_cache},
        "corpus_manifest": manifest_entries(entries),
        "feature_inventory": inventory,
        "nebius_feature_inventory": extracted,
        "extraction_records": extraction_records,
        "comparisons": comparisons,
        "token_usage": {"extraction": extraction_usage, "comparison": comparison_usage},
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "web-realism-audit.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    write_summary(args.out / "web-realism-summary.md", result)
    print(json.dumps({"out": str(args.out), "documents": len(entries), "firecrawl_credits": provider_usage["firecrawl_credits"], "comparisons": len(comparisons), "comparison_errors": sum(1 for row in comparisons if row["error"])}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
