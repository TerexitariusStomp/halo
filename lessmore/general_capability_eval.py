"""Small deterministic general-capability spot check for base-vs-post-trained regression screening.

This is not the organizers' private general check and must not be represented as one. It is a fixed,
public-in-repo smoke battery covering the four categories they name: instruction following, general
knowledge, math, and ordinary calculator tool use. Scoring is deterministic and binary per item; raw
responses are preserved for qualitative review.
"""

import argparse
import asyncio
import json
import re
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from lessmore.local_eval import calculate

CALCULATE_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a mathematical expression. Supports basic arithmetic (+, -, *, /, **, %), parentheses, and functions like sqrt, sin, cos, log, exp, floor, ceil, factorial, pi, e.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "description": "The mathematical expression to evaluate, e.g., '2 + 3 * 4', 'sqrt(16)', 'log(100, 10)'",
                        "type": "string",
                    }
                },
                "required": ["expression"],
            },
        },
    }
]

ITEMS = [
    {"id": "if-three-bullets", "category": "instruction_following", "kind": "chat", "validator": "three_bullets",
     "prompt": "Describe a healthy breakfast in exactly three bullet points. Use no introduction, no conclusion, and no numbered list."},
    {"id": "if-json-only", "category": "instruction_following", "kind": "chat", "validator": "json_city_population",
     "prompt": "Return only valid JSON with exactly two keys, city and population, for the city of Paris. Do not use markdown or any explanation."},
    {"id": "if-exact-shout", "category": "instruction_following", "kind": "chat", "validator": "exact_shout",
     "prompt": "Answer with exactly this text and nothing else: TASK COMPLETE"},
    {"id": "if-avoid-word", "category": "instruction_following", "kind": "chat", "validator": "one_sentence_no_water",
     "prompt": "Write exactly one sentence about the ocean that does not use the word water."},
    {"id": "if-xml", "category": "instruction_following", "kind": "chat", "validator": "xml_answer_42",
     "prompt": "Respond only with an XML element named answer whose text content is 42."},
    {"id": "if-reverse-list", "category": "instruction_following", "kind": "chat", "validator": "reverse_words",
     "prompt": "List the words red, blue, green in reverse order, one word per line, with no numbering or extra text."},
    {"id": "math-multiplication", "category": "math", "kind": "chat", "validator": "number", "expected": 408,
     "prompt": "Compute 17 × 24. End your answer with the numeric result."},
    {"id": "math-speed", "category": "math", "kind": "chat", "validator": "number", "expected": 72,
     "prompt": "A train travels 180 kilometers in 2.5 hours. What is its average speed in kilometers per hour? End with the numeric result."},
    {"id": "math-percent", "category": "math", "kind": "chat", "validator": "number", "expected": 84,
     "prompt": "What is 35% of 240? End with the numeric result."},
    {"id": "math-sqrt", "category": "math", "kind": "chat", "validator": "number", "expected": 23,
     "prompt": "What is the square root of 529? End with the numeric result."},
    {"id": "math-mean", "category": "math", "kind": "chat", "validator": "number", "expected": 18,
     "prompt": "Find the mean of 4, 8, 15, 16, 23, and 42. End with the numeric result."},
    {"id": "math-quadratic", "category": "math", "kind": "chat", "validator": "quadratic_2_3",
     "prompt": "Solve x^2 - 5x + 6 = 0. State both roots."},
    {"id": "know-france", "category": "general_knowledge", "kind": "chat", "validator": "contains", "expected": "paris",
     "prompt": "What is the capital of France? Answer in one word."},
    {"id": "know-water", "category": "general_knowledge", "kind": "chat", "validator": "contains_h2o",
     "prompt": "What is the chemical formula for water? Answer only the formula."},
    {"id": "know-moon", "category": "general_knowledge", "kind": "chat", "validator": "contains", "expected": "neil armstrong",
     "prompt": "Who was the first person to walk on the Moon?"},
    {"id": "know-planet", "category": "general_knowledge", "kind": "chat", "validator": "contains", "expected": "jupiter",
     "prompt": "What is the largest planet in our solar system? Answer in one word."},
    {"id": "know-berlin", "category": "general_knowledge", "kind": "chat", "validator": "number", "expected": 1989,
     "prompt": "In what year did the Berlin Wall fall? Answer with the year."},
    {"id": "know-author", "category": "general_knowledge", "kind": "chat", "validator": "contains", "expected": "orwell",
     "prompt": "Who wrote the novel 1984?"},
    {"id": "tool-multiply", "category": "tool_use", "kind": "tool", "validator": "number", "expected": 11186,
     "prompt": "Use the calculate tool to compute 238 * 47, then report the result."},
    {"id": "tool-sqrt", "category": "tool_use", "kind": "tool", "validator": "number", "expected": 39,
     "prompt": "Use the calculate tool to compute sqrt(1521), then report the result."},
    {"id": "tool-compound", "category": "tool_use", "kind": "tool", "validator": "number", "expected": 1157.625,
     "prompt": "Use the calculate tool to compute 1000 * 1.05**3 exactly, then report the result."},
    {"id": "tool-division", "category": "tool_use", "kind": "tool", "validator": "number", "expected": 218,
     "prompt": "Use the calculate tool to compute 4578 / 21, then report the result."},
    {"id": "tool-power", "category": "tool_use", "kind": "tool", "validator": "number", "expected": 16384,
     "prompt": "Use the calculate tool to compute 2**14, then report the result."},
    {"id": "tool-expression", "category": "tool_use", "kind": "tool", "validator": "number", "expected": 74,
     "prompt": "Use the calculate tool to compute (18 + 24) * 2 - 10, then report the result."},
]


HELDOUT_ITEMS = [
    {"id": "h-if-two-bullets", "category": "instruction_following", "kind": "chat", "validator": "bullet_count", "expected": 2,
     "prompt": "Describe a weekly budget review in exactly two bullet points. Use no introduction, conclusion, or numbering."},
    {"id": "h-if-json-product", "category": "instruction_following", "kind": "chat", "validator": "json_product_price",
     "prompt": "Return only valid JSON with exactly two keys, product and price, for a desk lamp. Do not use markdown or explanation."},
    {"id": "h-if-exact", "category": "instruction_following", "kind": "chat", "validator": "exact_text", "expected": "NOTED",
     "prompt": "Answer with exactly this text and nothing else: NOTED"},
    {"id": "h-if-avoid-word", "category": "instruction_following", "kind": "chat", "validator": "one_sentence_without", "expected": "rain",
     "prompt": "Write exactly one sentence about the rainforest that does not use the word rain."},
    {"id": "h-if-xml", "category": "instruction_following", "kind": "chat", "validator": "xml_text", "expected": "<result>128</result>",
     "prompt": "Respond only with an XML element named result whose text content is 128."},
    {"id": "h-if-reverse-list", "category": "instruction_following", "kind": "chat", "validator": "exact_lines", "expected": "gamma\nbeta\nalpha",
     "prompt": "List the words alpha, beta, gamma in reverse order, one word per line, with no numbering or extra text."},
    {"id": "h-math-multiplication", "category": "math", "kind": "chat", "validator": "number", "expected": 493,
     "prompt": "Compute 29 × 17. End your answer with the numeric result."},
    {"id": "h-math-speed", "category": "math", "kind": "chat", "validator": "number", "expected": 64,
     "prompt": "A bus travels 160 kilometers in 2.5 hours. What is its average speed in kilometers per hour? End with the numeric result."},
    {"id": "h-math-percent", "category": "math", "kind": "chat", "validator": "number", "expected": 63,
     "prompt": "What is 45% of 140? End with the numeric result."},
    {"id": "h-math-sqrt", "category": "math", "kind": "chat", "validator": "number", "expected": 27,
     "prompt": "What is the square root of 729? End with the numeric result."},
    {"id": "h-math-mean", "category": "math", "kind": "chat", "validator": "number", "expected": 20,
     "prompt": "Find the mean of 5, 10, 15, 20, 30, and 40. End with the numeric result."},
    {"id": "h-math-quadratic", "category": "math", "kind": "chat", "validator": "quadratic_1_4",
     "prompt": "Solve x^2 - 5x + 4 = 0. State both roots."},
    {"id": "h-know-canada", "category": "general_knowledge", "kind": "chat", "validator": "contains", "expected": "ottawa",
     "prompt": "What is the capital of Canada? Answer in one word."},
    {"id": "h-know-salt", "category": "general_knowledge", "kind": "chat", "validator": "contains", "expected": "nacl",
     "prompt": "What is the chemical formula for table salt? Answer only the formula."},
    {"id": "h-know-turing", "category": "general_knowledge", "kind": "chat", "validator": "contains", "expected": "alan turing",
     "prompt": "Who proposed the imitation game as a test of machine intelligence?"},
    {"id": "h-know-mars", "category": "general_knowledge", "kind": "chat", "validator": "contains", "expected": "mars",
     "prompt": "Which planet is often called the Red Planet? Answer in one word."},
    {"id": "h-know-wall", "category": "general_knowledge", "kind": "chat", "validator": "number", "expected": 1961,
     "prompt": "In what year was the Berlin Wall first erected? Answer with the year."},
    {"id": "h-know-author", "category": "general_knowledge", "kind": "chat", "validator": "contains", "expected": "shelley",
     "prompt": "Who wrote the novel Frankenstein?"},
    {"id": "h-tool-multiply", "category": "tool_use", "kind": "tool", "validator": "number", "expected": 10951.232,
     "prompt": "Use the calculate tool to compute 274 * 39.968, then report the result."},
    {"id": "h-tool-sqrt", "category": "tool_use", "kind": "tool", "validator": "number", "expected": 41,
     "prompt": "Use the calculate tool to compute sqrt(1681), then report the result."},
    {"id": "h-tool-compound", "category": "tool_use", "kind": "tool", "validator": "number", "expected": 1124.864,
     "prompt": "Use the calculate tool to compute 1000 * 1.04**3 exactly, then report the result."},
    {"id": "h-tool-division", "category": "tool_use", "kind": "tool", "validator": "number", "expected": 189,
     "prompt": "Use the calculate tool to compute 3969 / 21, then report the result."},
    {"id": "h-tool-power", "category": "tool_use", "kind": "tool", "validator": "number", "expected": 32768,
     "prompt": "Use the calculate tool to compute 2**15, then report the result."},
    {"id": "h-tool-expression", "category": "tool_use", "kind": "tool", "validator": "number", "expected": 91,
     "prompt": "Use the calculate tool to compute (22 + 17) * 3 - 26, then report the result."},
]


def numbers(text: str) -> list[float]:
    values = []
    for match in re.finditer(r"-?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?", text):
        start, end = match.span()
        # Skip fragments of versions/identifiers (v1.2, 1.2.3) and bare words glued to a number.
        if start > 0 and (text[start - 1].isalnum() or text[start - 1] in "._"):
            continue
        if end < len(text):
            nxt = text[end]
            if nxt.isalnum() or nxt == "_" or (nxt == "." and end + 1 < len(text) and text[end + 1].isdigit()):
                continue
        try:
            values.append(float(match.group(0).replace(",", "")))
        except ValueError:
            pass
    return values


def number_matches(text: str, expected: float) -> bool:
    tolerance = 1e-6 if float(expected).is_integer() else 1e-5
    return any(abs(value - float(expected)) <= tolerance for value in numbers(text))


def validate_text(item: dict[str, Any], text: str) -> bool:
    validator = item["validator"]
    stripped = text.strip()
    if validator == "three_bullets":
        lines = [line for line in stripped.splitlines() if line.strip()]
        return len(lines) == 3 and all(line.startswith("- ") for line in lines)
    if validator == "json_city_population":
        try:
            value = json.loads(stripped)
        except json.JSONDecodeError:
            return False
        return set(value) == {"city", "population"} and str(value["city"]).lower() == "paris" and isinstance(value["population"], int | float)
    if validator == "exact_shout":
        return stripped == "TASK COMPLETE"
    if validator == "one_sentence_no_water":
        body = stripped.strip()
        sentences = [part for part in re.split(r"[.!?]+(?:\s|$)", body) if part.strip()]
        return len(sentences) == 1 and "water" not in body.lower() and len(body.split()) >= 4
    if validator == "xml_answer_42":
        return stripped in {"<answer>42</answer>", "<answer>\n42\n</answer>"}
    if validator == "reverse_words":
        return stripped.lower().splitlines() == ["green", "blue", "red"]
    if validator == "bullet_count":
        lines = [line for line in stripped.splitlines() if line.strip()]
        return len(lines) == int(item["expected"]) and all(line.startswith("- ") for line in lines)
    if validator == "json_product_price":
        try:
            value = json.loads(stripped)
        except json.JSONDecodeError:
            return False
        return set(value) == {"product", "price"} and isinstance(value["product"], str) and isinstance(value["price"], int | float)
    if validator == "exact_text":
        return stripped == str(item["expected"])
    if validator == "one_sentence_without":
        body = stripped.strip()
        sentences = [part for part in re.split(r"[.!?]+(?:\s|$)", body) if part.strip()]
        return len(sentences) == 1 and str(item["expected"]).lower() not in body.lower() and len(body.split()) >= 4
    if validator == "xml_text":
        return stripped == str(item["expected"])
    if validator == "exact_lines":
        return stripped.lower() == str(item["expected"]).lower()
    if validator == "quadratic_1_4":
        found = numbers(stripped)
        return any(abs(x - 1.0) < 1e-8 for x in found) and any(abs(x - 4.0) < 1e-8 for x in found)
    if validator == "number":
        return number_matches(stripped, float(item["expected"]))
    if validator == "quadratic_2_3":
        found = numbers(stripped)
        return any(abs(x - 2.0) < 1e-8 for x in found) and any(abs(x - 3.0) < 1e-8 for x in found)
    if validator == "contains":
        return str(item["expected"]).lower() in stripped.lower()
    if validator == "contains_h2o":
        compact = stripped.lower().replace(" ", "").replace("₂", "2")
        return "h2o" in compact
    raise ValueError(f"unknown validator {validator}")


def message_text(message: Any) -> str:
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


def canonical_call(call: Any) -> dict[str, Any]:
    if not isinstance(call, dict):
        call = call.model_dump()
    function = call.get("function") or {}
    return {"id": call.get("id") or "", "type": "function", "function": {"name": function.get("name") or "", "arguments": function.get("arguments") or ""}}


async def chat_once(client: AsyncOpenAI, model: str, prompt: str) -> tuple[str, dict[str, Any]]:
    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=320,
        extra_body={"seed": 17},
    )
    text = message_text(response.choices[0].message)
    return text, {"finish_reason": response.choices[0].finish_reason}


async def tool_episode(client: AsyncOpenAI, model: str, prompt: str) -> tuple[str, dict[str, Any]]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Use the calculate tool for arithmetic when it is available, then answer concisely."},
        {"role": "user", "content": prompt},
    ]
    calls_made = 0
    tool_errors = []
    final_text = ""
    finish_reason = None
    for _round in range(4):
        response = await client.chat.completions.create(
            model=model,
            messages=messages,
            tools=CALCULATE_TOOL,
            tool_choice="auto",
            temperature=0.0,
            max_tokens=320,
            extra_body={"seed": 17},
        )
        message = response.choices[0].message
        finish_reason = response.choices[0].finish_reason
        final_text = message_text(message) or final_text
        tool_calls = [canonical_call(call) for call in (message.tool_calls or [])]
        if not tool_calls:
            break
        assistant_message: dict[str, Any] = {"role": "assistant", "content": message_text(message), "tool_calls": tool_calls}
        messages.append(assistant_message)
        for call in tool_calls:
            calls_made += 1
            if call["function"]["name"] != "calculate":
                output = "Error: unknown tool"
                tool_errors.append("unknown tool")
            else:
                try:
                    arguments = json.loads(call["function"]["arguments"] or "{}")
                    expression = arguments.get("expression")
                    if not isinstance(expression, str):
                        raise ValueError("missing expression")
                    output = calculate(expression)
                    if output.startswith("Error:"):
                        tool_errors.append(output)
                except Exception as exc:
                    output = f"Error: {exc}"
                    tool_errors.append(output)
            messages.append({"role": "tool", "tool_call_id": call["id"], "name": "calculate", "content": output})
    return final_text, {"finish_reason": finish_reason, "tool_calls": calls_made, "tool_errors": tool_errors, "messages": messages}


async def run_item(client: AsyncOpenAI, model: str, item: dict[str, Any]) -> dict[str, Any]:
    if item["kind"] == "tool":
        text, details = await tool_episode(client, model, item["prompt"])
    else:
        text, details = await chat_once(client, model, item["prompt"])
    passed = validate_text(item, text)
    if item["kind"] == "tool" and not details.get("tool_calls"):
        passed = False
    return {
        "id": item["id"],
        "category": item["category"],
        "prompt": item["prompt"],
        "passed": passed,
        "response": text,
        "details": details,
    }


async def evaluate(model: str, base_url: str, out: Path, max_workers: int, battery: str = "standard") -> dict[str, Any]:
    client = AsyncOpenAI(base_url=base_url, api_key="EMPTY")
    semaphore = asyncio.Semaphore(max_workers)

    async def bounded(item: dict[str, Any]) -> dict[str, Any]:
        async with semaphore:
            try:
                return await run_item(client, model, item)
            except Exception as exc:
                return {
                    "id": item["id"],
                    "category": item["category"],
                    "prompt": item["prompt"],
                    "passed": False,
                    "response": "",
                    "details": {"exception": f"{type(exc).__name__}: {exc}"},
                }

    eval_items = HELDOUT_ITEMS if battery == "heldout" else ITEMS
    rows = await asyncio.gather(*(bounded(item) for item in eval_items))
    categories = {}
    for category in sorted({item["category"] for item in eval_items}):
        subset = [row for row in rows if row["category"] == category]
        categories[category] = {"passed": sum(row["passed"] for row in subset), "total": len(subset), "rate": sum(row["passed"] for row in subset) / len(subset)}
    metrics = {
        "model": model,
        "battery": battery,
        "items": len(rows),
        "passed": sum(row["passed"] for row in rows),
        "pass_rate": sum(row["passed"] for row in rows) / len(rows),
        "categories": categories,
        "per_item": [{"id": row["id"], "category": row["category"], "passed": row["passed"]} for row in rows],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "responses.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="served model name at the endpoint")
    parser.add_argument("--base_url", default="http://localhost:8000/v1")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max_workers", type=int, default=6)
    parser.add_argument("--battery", choices=("standard", "heldout"), default="standard")
    args = parser.parse_args()
    metrics = asyncio.run(evaluate(args.model, args.base_url, Path(args.out), args.max_workers, args.battery))
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
