#!/usr/bin/env python
"""Collect real allocation/constraint grounding cases with Firecrawl search and scrape APIs."""
import argparse
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "realworld-grounding"
API = "https://api.firecrawl.dev/v2"
LAST_CALL = [0.0]

CASES = [
 {"id":"municipal-fund-balance","query":"GFOA fund balance guidelines at least two months operating expenditures general fund","prefer":["gfoa.org"],"pages":1,"problem":"Municipal general-fund reserves allocate scarce cash between current services and insolvency protection.","constraint":"GFOA-style floor: maintain no less than two months of regular general-fund operating revenues or expenditures.","terms":["two months","minimum","fund balance"]},
 {"id":"yale-endowment-spending","query":"Yale endowment spending rule 5.25 percent smoothing formula","prefer":["yale.edu"],"pages":1,"problem":"An endowment allocates annual spending between present programs and long-run purchasing power.","constraint":"Yale's spending rule smooths payouts and uses a target spending rate around 5.25% of market value.","terms":["5.25","spending rule","market value"]},
 {"id":"fema-hma-cost-share","query":"FEMA HMA cost share guide 75 percent eligible costs 25 percent","prefer":["fema.gov","ecfr.gov"],"pages":1,"problem":"Federal mitigation grants allocate project costs across federal and non-federal applicants.","constraint":"Standard FEMA hazard-mitigation cost share is up to 75% federal and at least 25% non-federal.","terms":["75%","25%","75 percent","25 percent","75 / 25","cost share"],"quote_hint":"In general, HMA funds may be used"},
 {"id":"colorado-river-compact","query":"Colorado River Compact 7.5 million acre-feet allocation upper lower basin official","prefer":["usbr.gov","crsreports.congress.gov","doi.gov"],"problem":"The Colorado River Compact allocates a finite river flow among basins and states under senior legal constraints.","constraint":"The 1922 compact apportions 7.5 million acre-feet annually to each of the Upper and Lower Basins.","terms":["7,500,000","7.5 million","acre-feet"]},
 {"id":"crisis-ventilator-triage","query":"ventilator allocation guidelines SOFA score PDF state department health","prefer":["nj.gov","michigan.gov","hhs.gov","alaska.gov","nh.gov"],"problem":"Hospital crisis standards allocate ventilators or critical-care beds when demand exceeds supply.","constraint":"Triage frameworks use sequential organ failure assessment (SOFA) scores and explicit tie-breakers rather than first-come allocation.","terms":["SOFA","ventilator","allocation"],"quote_hint":"1-8 scale","urls":["https://nj.gov/health/legal/covid19/12-16-20_ExecutiveDirectiveNo20-006_AllocationPolicy.revised.pdf","https://www.nj.gov/health/legal/covid19/AllocationMemoRevised.pdf"]},
 {"id":"prior-appropriation-water","query":"prior appropriation water rights allocation first in time first in right state official","prefer":["idaho.gov","ca.gov","colorado.gov","usbr.gov"],"pages":1,"problem":"Western water-rights systems allocate scarce water among competing users by priority when supply is short.","constraint":"Prior appropriation allocates by seniority: first in time is first in right; junior rights are curtailed before senior rights.","terms":["first in time","first in right","priority"],"quote_hint":"The priority date is the date"},
 {"id":"nsf-access-compute","query":"NSF ACCESS project types allocation credits Explore Discover Accelerate Maximize","prefer":["access-ci.org","nsf.gov"],"pages":1,"problem":"Cyberinfrastructure programs allocate finite supercomputing capacity among research projects.","constraint":"ACCESS allocations use tiered credit limits: Explore 400,000, Discover 1,500,000 and Accelerate 3,000,000 ACCESS credits; Maximize is reviewed in resource units every six months.","terms":["400,000","1,500,000","3,000,000","credit limit"]},
]


def request_json(method, path, key, payload=None, tries=5):
    data = None if payload is None else json.dumps(payload).encode()
    for attempt in range(tries):
        time.sleep(max(0.0, 4.5 - (time.time() - LAST_CALL[0])))
        LAST_CALL[0] = time.time()
        req = urllib.request.Request(API + path, data=data, headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"}, method=method)
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.load(r), None
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            retry = e.code in (408,409,425,429) or e.code >= 500
            err = f"HTTP {e.code}: {detail}"
        except Exception as e:
            retry, err = True, f"{type(e).__name__}: {e}"
        if not retry or attempt == tries - 1:
            return None, err
        time.sleep(min(30, 2 ** attempt + 0.2))
    return None, "unreachable"


def domain(url):
    d = urlparse(url).netloc.lower()
    return d[4:] if d.startswith("www.") else d


def choose_urls(results, prefer, count=2):
    rows, seen = [], set()
    def rank(x):
        d = domain(x.get("url",""))
        pd = next((i for i,p in enumerate(prefer) if d == p or d.endswith("."+p)), 99)
        bad = 1 if any(s in d for s in ("scribd","scispace","bondbuyer","reddit","wikipedia")) else 0
        return (bad, pd, x.get("position",99))
    for x in sorted(results, key=rank):
        u = x.get("url","")
        if u and u not in seen and u.startswith("http"):
            seen.add(u)
            rows.append(x)
        if len(rows) == count:
            break
    return rows


def sentences(text):
    text = re.sub(r"\s+", " ", re.sub(r"\[[^]]*\]\([^)]*\)", " ", text))
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+", text) if len(x.strip()) > 35]


def quote(markdown, terms, hint=""):
    chunks = sentences(markdown)
    lines = [re.sub(r"\s+", " ", x).strip() for x in markdown.splitlines()]
    for i, line in enumerate(lines):
        if len(line) > 8 and (re.search(r"\d", line) or any(t.lower() in line.lower() for t in terms)):
            chunks.append(" ".join(x for x in lines[max(0,i-1):min(len(lines),i+2)] if x))
    scored = []
    for s in chunks:
        low = s.lower()
        score = (8 if hint and hint.lower() in low else 0) + sum(2 for t in terms if t.lower() in low) + sum(1 for x in re.findall(r"(?:\d+(?:\.\d+)?\s*(?:%|percent)|\d[\d,.]*\s*(?:million|acre-feet|months|credits))", low))
        if score:
            scored.append((score, len(s), s))
    if not scored:
        return "No concise matching quote extracted; inspect raw scrape."
    return max(scored, key=lambda x:(x[0],-abs(x[1]-300)))[2][:900]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key-file", default="/tmp/halokeys/fc_key.txt")
    ap.add_argument("--pages-per-case", type=int, default=2)
    args = ap.parse_args()
    key = Path(args.key_file).read_text().strip()
    before, err0 = request_json("GET", "/team/credit-usage", key)
    cases, searches, scrapes, failures = [], {}, {}, []
    for case in CASES:
        res, err = request_json("POST", "/search", key, {"query":case["query"],"limit":6})
        if err or not res or not res.get("success"):
            failures.append({"case":case["id"],"stage":"search","error":err or "search unsuccessful"})
            continue
        searches[case["id"]] = res
        chosen = [{"url":u} for u in case.get("urls", [])] or choose_urls(res.get("data",{}).get("web",[]), case["prefer"], min(args.pages_per_case, case.get("pages", 2)))
        pages = []
        for picked in chosen:
            url = picked["url"]
            scr, serr = request_json("POST", "/scrape", key, {"url":url,"formats":["markdown"],"onlyMainContent":True,"timeout":60000})
            if serr or not scr or not scr.get("success"):
                failures.append({"case":case["id"],"stage":"scrape","url":url,"error":serr or "scrape unsuccessful"})
                continue
            data = scr.get("data",{})
            md = data.get("markdown") or ""
            meta = data.get("metadata") or {}
            pages.append({"url":url,"title":meta.get("title") or picked.get("title") or "untitled","quote":quote(md,case["terms"],case.get("quote_hint","")),"markdown_chars":len(md)})
            hint_at = md.lower().find((case.get("quote_hint") or "")[:32].lower()) if case.get("quote_hint") else -1
            start = max(0, hint_at - 500) if hint_at >= 0 else 0
            scrapes[f"{case['id']}:{url}"] = {"data":{**data,"markdown":md[start:start+12000]},"metadata":{"trimmed_markdown_chars":min(len(md)-start,12000),"original_markdown_chars":len(md),"excerpt_start":start}}
            time.sleep(0.5)
        if pages:
            cases.append({"id":case["id"],"allocation_problem":case["problem"],"floor_or_constraint":case["constraint"],"sources":[{"url":p["url"],"title":p["title"],"citation_quote":p["quote"]} for p in pages]})
    after, err1 = request_json("GET", "/team/credit-usage", key)
    hist, herr = request_json("GET", "/team/credit-usage/historical?byApiKey=true", key)
    b = (before or {}).get("data",{}).get("remainingCredits")
    a = (after or {}).get("data",{}).get("remainingCredits")
    result = {"metadata":{"cases_requested":len(CASES),"cases_collected":len(cases),"pages_per_case":args.pages_per_case,"credits_remaining_before":b,"credits_remaining_after":a,"credits_used":round(b-a,3) if b is not None and a is not None else None,"credit_endpoint_errors":[err0,err1,herr],"api_key_credits_used_historical":sum(x.get("creditsUsed",0) for x in (hist or {}).get("periods",[])) if hist else None,"failures":failures},"cases":cases}
    raw = {"searches":searches,"scrapes":scrapes}
    OUT.mkdir(parents=True, exist_ok=True)
    plain = []
    for c in cases:
        plain.append(f"{c['id']}\nProblem: {c['allocation_problem']}\nConstraint: {c['floor_or_constraint']}")
        plain.extend(f"Source: {s['title']} — {s['url']}\nQuote: {s['citation_quote']}" for s in c["sources"])
        plain.append("")
    for name,obj in [("cases.json",result),("raw-firecrawl.json",raw),("cases.txt","TEXT")]:
        text = "\n".join(plain) if obj == "TEXT" else json.dumps(obj, indent=2, sort_keys=True)
        if key in text:
            raise RuntimeError("refusing to write output containing API key")
        (OUT/name).write_text(text)
    print(json.dumps(result["metadata"], indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
