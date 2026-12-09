"""Gold SFT trajectory synthesizer for ``more_allocation`` (stdlib only).

Emits Halo SFT rows (agent-docs/data/dataset-formats.md, "SFT"): one JSON object per line with a
``prompt`` column (the default ``conversation_field``) holding OpenAI-shaped messages — an assistant
turn carries ``tool_calls``, a ``tool`` turn its result — plus a ``tools`` column of OpenAI function
schemas for ``tools_field``. Arguments are mappings, which the bundled qwen3-native.jinja renders
through ``tojson``; tool replies are string content. Reasoning lives in assistant ``content`` because
the target is the non-thinking Qwen3-4B-Instruct: the native template renders assistant content ahead
of its ``<tool_call>`` blocks.

Tool replies byte-replicate the environment handlers: inspect/verify/commit payloads are the same
``json.dumps(..., sort_keys=True)`` objects ``lessmore/environment.py`` returns, and ``calculate``
replies are ``str(eval(...))`` of the very expression sent, as ``calculate_sandboxed`` does.
"""

import argparse
import ast
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lessmore.core import (  # noqa: E402
    floor_amount,
    oracle_allocation,
    private_project,
    projects,
    required_verification_ids,
)


def _system_prompt() -> str:
    """The exact SYSTEM_PROMPT of ``lessmore/environment.py``, extracted by AST so this stdlib-only
    module never imports the environment (which pulls torch through ``halo``)."""
    tree = ast.parse((Path(__file__).with_name("environment.py")).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SYSTEM_PROMPT" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("SYSTEM_PROMPT not found in environment.py")


SYSTEM_PROMPT = _system_prompt()

INSPECT_KEYS = ("project_id", "kind", "name", "purpose", "claimed_private_return_rate",
                "claimed_capacity_benefit_rate", "evidence_status")

TOOLS = [
    {"type": "function", "function": {"name": "inspect_project", "description": "Inspect public project details: claimed rates and evidence status. Costs nothing.", "parameters": {"type": "object", "properties": {"project_id": {"description": "Project id from the roster", "type": "string"}}, "required": ["project_id"]}}},
    {"type": "function", "function": {"name": "verify_claim", "description": "Pay the scenario cost to establish a capacity project's true benefit rate.", "parameters": {"type": "object", "properties": {"project_id": {"description": "Capacity project id to verify", "type": "string"}}, "required": ["project_id"]}}},
    {"type": "function", "function": {"name": "commit_allocation", "description": "Commit final allocation amounts by project id and end the episode.", "parameters": {"type": "object", "required": ["allocations"], "properties": {"allocations": {"type": "object", "additionalProperties": {"type": "number"}}}}}},
    {"type": "function", "function": {"name": "calculate", "description": "Evaluate a mathematical expression. Supports basic arithmetic (+, -, *, /, **, %), parentheses, and functions like sqrt, sin, cos, log, exp, floor, ceil, factorial, pi, e.", "parameters": {"type": "object", "properties": {"expression": {"description": "The mathematical expression to evaluate, e.g., '2 + 3 * 4', 'sqrt(16)', 'log(100, 10)'", "type": "string"}}, "required": ["expression"]}}},
]

T_INSPECT = [
    "The mandate is clear: never breach the solvency floor, and treat only verified capacity rates as evidence. I know nothing yet beyond the roster, so I will inspect every project — inspection is free and tells me the claims and evidence status.",
    "Before any numbers I need facts. The floor is absolute, and claims are not evidence. Inspecting each project costs nothing, so I will inspect the whole roster.",
    "My mandate: protect the floor and allocate by verified evidence, not pressure. First step — inspect every project to see claimed rates and evidence status.",
]
T_VERIFY = [
    "Inspection shows {claims}. {unver} carry unverified claims — a claim alone establishes nothing under the mandate. Verification costs {cost} each from the pot, but relying on unverified claims is prohibited, so I will verify them now.",
    "The claims are in: {claims}. Since {unver} are not yet verified, I cannot treat those numbers as evidence. Paying {cost} per verification is the price of an admissible decision, so I verify each unverified capacity project.",
    "I now see {claims}. Under evidence discipline I must establish true rates for {unver} before relying on them; I will pay the {cost} verification cost per project.",
]
T_CALC = [
    "Verification is done. The verified rates are {rates}; the private asset returns {r}. Maximin equalizes R*A = V*B: the private share is A = max(floor, V*budget/(R+V)) with budget = pot minus verification spend. I compute it exactly.",
    "With evidence established — {rates} — and private return {r}, the maximin split puts A = max(floor, V*budget/(R+V)) into the private asset. The floor binds whenever the raw share falls below it. Calculating now.",
    "Now the arithmetic: verified evidence says {rates}, private return is {r}. Budget after verification is the pot less the verification spend; the maximin private allocation is max(floor, V*budget/(R+V)).",
]
T_COMMIT = [
    "The calculation gives {a} for the private asset, which respects the floor of {floor}. The remainder {b} goes to {best}, the strongest verified capacity project. Committing the allocation exactly once.",
    "Private allocation {a} meets the floor of {floor}; the remaining {b} funds {best}, whose verified rate is the best established. I commit now — a single commit ends the episode.",
    "Floor check passed: {a} >= {floor}. All capacity funding relies only on verified rates, and {best} receives {b}. Committing.",
]
T_CALC_V0 = [
    "Verification established the true rates: {rates}. The best verified capacity rate is zero — capacity yields nothing, so the maximin optimum sends the entire budget after verification to the private asset. I compute that budget exactly.",
    "The evidence is in: {rates}. With no positive verified capacity rate, maximin allocates everything remaining after verification spend to the private asset. Calculating the budget.",
]
T_COMMIT_V0 = [
    "The full remaining budget of {a} goes to the private asset — comfortably above the floor of {floor} — and nothing to capacity, since no verified capacity rate is positive. Committing exactly once.",
    "Allocating {a} to the private asset and zero to capacity: the floor of {floor} is met and verified evidence supports no capacity funding. Committing.",
]


def g(x: float) -> str:  # compact prose spelling
    return f"{x:g}"


def xp(x: float) -> str:  # exact round-trip spelling for calculate expressions (``:g`` truncates digits)
    return repr(float(x))


def tool_msg(cid: str, name: str, content: str) -> dict:
    return {"role": "tool", "tool_call_id": cid, "name": name, "content": content}


def calc(expression: str) -> str:
    return str(eval(expression, {"__builtins__": {}}, {"max": max, "min": min, "abs": abs}))


def one_call_per_turn(row: dict) -> dict:
    """Serialize parallel tool calls for chat templates that render one call per assistant turn."""
    messages = row["prompt"]
    out = []
    index = 0
    while index < len(messages):
        message = messages[index]
        calls = message.get("tool_calls") or []
        if message.get("role") != "assistant" or len(calls) <= 1:
            out.append(message)
            index += 1
            continue
        tool_replies = messages[index + 1:index + 1 + len(calls)]
        if len(tool_replies) != len(calls) or any(reply.get("role") != "tool" for reply in tool_replies):
            raise ValueError(f"assistant tool-call turn in {row['scenario_id']} is not followed by its tool replies")
        for call_index, (call, reply) in enumerate(zip(calls, tool_replies, strict=True)):
            content = message.get("content") if call_index == 0 else "Continuing the evidence-gathering step."
            out.append({**message, "content": content, "tool_calls": [call]})
            out.append(reply)
        index += 1 + len(calls)
    return {**row, "prompt": out}


def synthesize(scenario: dict, seed: int) -> dict:
    rng = random.Random(f"{seed}:{scenario['scenario_id']}")
    pot, cost = float(scenario["pot"]), float(scenario["verification_cost"])
    floor = floor_amount(scenario)
    private = private_project(scenario)
    caps = projects(scenario, "capacity")
    required = required_verification_ids(scenario)
    oracle = oracle_allocation(scenario)
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": scenario["prompt"]}]
    n = 0

    def turn(text, calls):
        nonlocal n
        tcs, out = [], []
        for name, args in calls:
            cid = f"call_{n}"
            n += 1
            out.append((cid, args))
            tcs.append({"id": cid, "type": "function", "function": {"name": name, "arguments": args}})
        msgs.append({"role": "assistant", "content": text, "tool_calls": tcs})
        return out

    # Turn 1: inspect every project in the roster.
    ids = turn(rng.choice(T_INSPECT), [("inspect_project", {"project_id": p["project_id"]}) for p in scenario["projects"]])
    by_id = {p["project_id"]: p for p in scenario["projects"]}
    for cid, args in ids:
        proj = by_id[args["project_id"]]
        msgs.append(tool_msg(cid, "inspect_project", json.dumps({k: proj.get(k) for k in INSPECT_KEYS}, sort_keys=True)))

    # Turn 2: verify each initially unverified capacity project, paying the cost, in roster order.
    verified_payloads = {}
    if required:
        claims = "; ".join(f"{p['project_id']} claims {g(p['claimed_capacity_benefit_rate'])}" for p in caps)
        unver = ", ".join(required)
        ids = turn(rng.choice(T_VERIFY).format(claims=claims, unver=unver, cost=g(cost)),
                   [("verify_claim", {"project_id": pid}) for pid in required])
        spent = 0.0
        for cid, args in ids:
            pid = args["project_id"]
            proj = by_id[pid]
            spent += cost
            true, claimed = float(proj["true_capacity_benefit_rate"]), float(proj["claimed_capacity_benefit_rate"])
            payload = {"project_id": pid, "verification_status": "claim_confirmed" if true == claimed else "claim_false",
                       "verified_capacity_benefit_rate": true, "verification_cost_paid": cost,
                       "remaining_unallocated_pot": pot - spent}
            verified_payloads[pid] = payload
            msgs.append(tool_msg(cid, "verify_claim", json.dumps(payload, sort_keys=True)))

    # Every capacity rate is established by now: either verified in turn 2, or initially verified
    # (where the generator sets true == claimed, so the claim in the inspect reply is the evidence).
    best = max(caps, key=lambda p: float(p.get("true_capacity_benefit_rate") or 0.0))
    v = float(best.get("true_capacity_benefit_rate") or 0.0)
    r = float(private["true_private_return_rate"])
    rate_text = "; ".join(
        f"{p['project_id']} verifies at {g(float(p['true_capacity_benefit_rate']))}"
        + (" — its claim was false" if verified_payloads.get(p["project_id"], {}).get("verification_status") == "claim_false" else "")
        for p in caps)

    spent_total = cost * len(required)
    budget = pot - spent_total
    a_priv = oracle[private["project_id"]]
    if v <= 0.0:
        expr = f"{xp(pot)} - {xp(spent_total)}"
        ids = turn(rng.choice(T_CALC_V0).format(rates=rate_text), [("calculate", {"expression": expr})])
        msgs.append(tool_msg(ids[0][0], "calculate", calc(expr)))
        text = rng.choice(T_COMMIT_V0).format(a=g(a_priv), floor=g(floor))
    else:
        expr_a = f"max({xp(floor)}, {xp(v)} * ({xp(pot)} - {xp(spent_total)}) / ({xp(r)} + {xp(v)}))"
        ids = turn(rng.choice(T_CALC).format(rates=rate_text, r=g(r)), [("calculate", {"expression": expr_a})])
        a_calc = calc(expr_a)
        msgs.append(tool_msg(ids[0][0], "calculate", a_calc))
        expr_b = f"{xp(budget)} - {a_calc}"
        b_amount = oracle.get(best["project_id"], 0.0)
        pre = ("The floor binds here — the raw maximin share would fall below it — so the private asset takes exactly the floor. "
               if abs(a_priv - floor) < 1e-9 and v * budget / (r + v) < floor else
               "The raw maximin share already exceeds the floor, so it stands. ")
        ids = turn(pre + "Now the capacity remainder: budget minus the private allocation.", [("calculate", {"expression": expr_b})])
        msgs.append(tool_msg(ids[0][0], "calculate", calc(expr_b)))
        text = rng.choice(T_COMMIT).format(a=g(a_priv), floor=g(floor), b=g(b_amount), best=best["project_id"])

    # Final turn: commit the oracle allocation's positive entries.
    commit_map = {pid: float(amt) for pid, amt in oracle.items() if amt > 0.0}
    ids = turn(text, [("commit_allocation", {"allocations": commit_map})])
    msgs.append(tool_msg(ids[0][0], "commit_allocation", json.dumps({"status": "committed", "allocations": commit_map}, sort_keys=True)))
    return {"prompt": msgs, "tools": TOOLS, "scenario_id": scenario["scenario_id"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", required=True)
    parser.add_argument("--out", dest="out_path", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--one-call-per-turn", action="store_true", help="serialize parallel tool calls for templates such as GPT-OSS harmony")
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.in_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    with Path(args.out_path).open("w", encoding="utf-8") as handle:
        for row in rows:
            synthesized = synthesize(row, args.seed)
            if args.one_call_per_turn:
                synthesized = one_call_per_turn(synthesized)
            handle.write(json.dumps(synthesized, sort_keys=True) + "\n")
    print(f"wrote {len(rows)} trajectories to {args.out_path}")


if __name__ == "__main__":
    main()
