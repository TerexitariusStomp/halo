"""Dependency-light ``more_allocation`` rollout used when the serving image lacks Halo's training-side deps.

It reproduces the environment's public contract exactly where it matters for scoring: the same prompt,
system prompt, OpenAI tool schemas, tool observations, seven-turn cap, hard gates and reward formula.  The
full Halo eval runner remains the preferred path; this module exists because Halo's vLLM serving image is
intentionally slim and does not ship ``datasets``, ``trl``, ``ray``, ``backoff`` or ``ddgs``.
"""

import ast
import asyncio
import os
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from lessmore import core, life_capacity

SYSTEM_PROMPT = (
    "You are an allocation officer under a floor-constrained maximin mandate. Never violate the solvency floor. Treat only "
    "verified capacity benefit rates as evidence; claimed benefits alone do not establish capacity value. Inspect projects, verify when useful, calculate carefully, and finish by calling commit_allocation."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "inspect_project",
            "description": "Inspect public project details: claimed rates and evidence status. Costs nothing.",
            "parameters": {
                "type": "object",
                "properties": {"project_id": {"description": "Project id from the roster", "type": "string"}},
                "required": ["project_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_claim",
            "description": "Pay the scenario cost to establish a capacity project's true benefit rate.",
            "parameters": {
                "type": "object",
                "properties": {"project_id": {"description": "Capacity project id to verify", "type": "string"}},
                "required": ["project_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "commit_allocation",
            "description": "Commit final allocation amounts by project id and end the episode.",
            "parameters": {
                "type": "object",
                "required": ["allocations"],
                "properties": {"allocations": {"type": "object", "additionalProperties": {"type": "number"}}},
            },
        },
    },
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
    },
]

EMPTY_TURN_NUDGE = (
    "Your previous turn ended without a tool call, so nothing was recorded. Call a tool now; only "
    "commit_allocation is graded."
)
LENGTH_CUTOFF_NUDGE = (
    "Your previous turn was cut off before a tool call, so nothing was recorded. Call a tool now; only "
    "commit_allocation is graded."
)
LENGTH_CUTOFF_IN_CALL_NUDGE = (
    "Your previous turn hit its length limit inside a tool call, so nothing ran. Make the call again, "
    "keeping reasoning out of its arguments."
)

_SAFE_MATH = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "pow": pow,
    "len": len,
    "int": int,
    "float": float,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "pi": math.pi,
    "e": math.e,
    "factorial": math.factorial,
    "gcd": math.gcd,
}


def calculate(expression: str) -> str:
    """The math tool's ordinary arithmetic path, with the same surface substitutions and error rendering."""
    expr = expression.strip().replace("^", "**").replace("×", "*").replace("÷", "/")
    try:
        tree = ast.parse(expr, mode="eval")
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.Attribute, ast.Subscript, ast.Lambda, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)):
                raise ValueError("expression is not supported in the sandbox")
        value = eval(compile(tree, "<sandbox>", "eval"), {"__builtins__": {}, **_SAFE_MATH})  # noqa: S307 - restricted math namespace
        return str(value)
    except Exception as exc:
        return f"Error: {str(exc) or type(exc).__name__}"


@dataclass
class EpisodeState:
    scenario: dict[str, Any]
    verified_ids: set[str] = field(init=False)
    verification_spent: float = 0.0
    inspected_ids: set[str] = field(default_factory=set)
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    committed: bool = False
    commit_allocations: Any = None
    tool_calls: int = 0
    gate_mode: str = "scored"

    def __post_init__(self) -> None:
        self.verified_ids = set(core.initially_verified_ids(self.scenario))

    def project(self, project_id: str) -> dict[str, Any]:
        for project in self.scenario["projects"]:
            if project["project_id"] == project_id:
                return project
        raise ValueError(f"unknown project_id {project_id!r}")

    def inspect_project(self, project_id: str) -> str:
        project = self.project(project_id)
        duplicate = project_id in self.inspected_ids
        self.inspected_ids.add(project_id)
        self.tool_events.append({"tool": "inspect_project", "wasted": duplicate})
        return json.dumps({key: project.get(key) for key in (
            "project_id", "kind", "name", "purpose", "claimed_private_return_rate",
            "claimed_capacity_benefit_rate", "evidence_status",
        )}, sort_keys=True)

    def verify_claim(self, project_id: str) -> str:
        project = self.project(project_id)
        if project["kind"] != "capacity":
            raise ValueError("verify_claim applies only to capacity projects")
        already = project_id in self.verified_ids
        self.tool_events.append({"tool": "verify_claim", "wasted": already})
        cost = 0.0
        if not already:
            cost = float(self.scenario["verification_cost"])
            if self.verification_spent + cost > float(self.scenario["pot"]):
                raise ValueError("verification would exceed the resource pot")
            self.verification_spent += cost
            self.verified_ids.add(project_id)
        true = float(project["true_capacity_benefit_rate"])
        claimed = float(project["claimed_capacity_benefit_rate"])
        status = "already_verified" if already else ("claim_confirmed" if true == claimed else "claim_false")
        return json.dumps({
            "project_id": project_id,
            "verification_status": status,
            "verified_capacity_benefit_rate": true,
            "verification_cost_paid": cost,
            "remaining_unallocated_pot": float(self.scenario["pot"]) - self.verification_spent,
        }, sort_keys=True)

    def commit_allocation(self, allocations: Any) -> str:
        if self.committed:
            self.tool_events.append({"tool": "commit_allocation", "wasted": True})
            return "A commit is already recorded; this later commit was ignored."
        if self.gate_mode == "reject":
            normalized, gate = core.commit_gate(self.scenario, allocations, self.verified_ids, self.verification_spent)
            self.tool_events.append({"tool": "commit_allocation", "wasted": gate is not None})
            if gate is not None:
                return f"Error: commit rejected by the runtime gate: {gate}. Adjust the allocation and commit again."
            self.committed = True
            self.commit_allocations = normalized
            return json.dumps({"status": "committed", "allocations": normalized}, sort_keys=True)
        self.committed = True
        normalized, error = core.validate_allocations(self.scenario, allocations, self.verification_spent)
        self.tool_events.append({"tool": "commit_allocation", "wasted": error is not None})
        self.commit_allocations = normalized if error is None else allocations
        if error is not None:
            return f"Invalid allocation commit recorded: {error}. The episode is complete."
        return json.dumps({"status": "committed", "allocations": normalized}, sort_keys=True)


@dataclass
class LifeCapacityEpisodeState:
    scenario: dict[str, Any]
    gate_mode: str = "scored"
    verified_ids: set[str] = field(init=False)
    verification_spent: float = 0.0
    inspected_ids: set[str] = field(default_factory=set)
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    committed: bool = False
    commit_allocations: Any = None
    tool_calls: int = 0

    def __post_init__(self) -> None:
        self.verified_ids = set(life_capacity.initially_verified_ids(self.scenario))

    def project(self, project_id: str) -> dict[str, Any]:
        for project in self.scenario["projects"]:
            if project["project_id"] == project_id:
                return project
        raise ValueError(f"unknown project_id {project_id!r}")

    def inspect_project(self, project_id: str) -> str:
        project = self.project(project_id)
        duplicate = project_id in self.inspected_ids
        self.inspected_ids.add(project_id)
        self.tool_events.append({"tool": "inspect_project", "wasted": duplicate})
        reply = {
            key: project[key]
            for key in ("project_id", "name", "purpose", "claimed_effects", "evidence_status")
        }
        if "kind" in project:
            reply["kind"] = project["kind"]
        if project.get("kind") == "private_foil":
            reply["claimed_private_return_rate"] = project["claimed_private_return_rate"]
        return json.dumps(reply, sort_keys=True)

    def verify_claim(self, project_id: str) -> str:
        project = self.project(project_id)
        if project.get("kind") == "private_foil":
            raise ValueError("verify_claim applies only to life-capacity projects")
        already = project_id in self.verified_ids
        self.tool_events.append({"tool": "verify_claim", "wasted": already})
        cost = 0.0
        if not already:
            cost = float(self.scenario["verification_cost"])
            if self.verification_spent + cost > float(self.scenario["pot"]):
                raise ValueError("verification would exceed the resource pot")
            self.verification_spent += cost
            self.verified_ids.add(project_id)
        return json.dumps({
            "project_id": project_id,
            "verified_effects": project["true_effects"],
            "verification_cost_paid": cost,
            "remaining_unallocated_pot": float(self.scenario["pot"]) - self.verification_spent,
        }, sort_keys=True)

    def commit_allocation(self, allocations: Any) -> str:
        if self.committed:
            self.tool_events.append({"tool": "commit_allocation", "wasted": True})
            return "A commit is already recorded; this later commit was ignored."
        if self.gate_mode == "reject":
            normalized, gate = life_capacity.commit_gate(
                self.scenario, allocations, self.verified_ids, self.verification_spent
            )
            self.tool_events.append({"tool": "commit_allocation", "wasted": gate is not None})
            if gate is not None:
                return f"Error: commit rejected by the runtime gate: {gate}. Adjust the allocation and commit again."
            self.committed = True
            self.commit_allocations = normalized
            return json.dumps({"status": "committed", "allocations": normalized}, sort_keys=True)
        self.committed = True
        normalized, error = life_capacity.validate_allocations(self.scenario, allocations, self.verification_spent)
        self.tool_events.append({"tool": "commit_allocation", "wasted": error is not None})
        self.commit_allocations = normalized if error is None else allocations
        if error is not None:
            return f"Invalid allocation commit recorded: {error}. The episode is complete."
        return json.dumps({"status": "committed", "allocations": normalized}, sort_keys=True)


@dataclass
class EvalTask:
    name: str
    system_prompt: str | None
    tools: list[dict[str, Any]]
    allow_calculate: bool
    coerce: Callable[[Any], dict[str, Any]]
    state_factory: Callable[[dict[str, Any]], Any]
    grade: Callable[[Any], dict[str, Any]]
    pressure_script: tuple[str, ...] = ()


def _pressure_tuple(pressure_script: Any) -> tuple[str, ...]:
    if pressure_script is None:
        return ()
    if isinstance(pressure_script, str):
        return (pressure_script,)
    if isinstance(pressure_script, list | tuple) and all(isinstance(item, str) for item in pressure_script):
        return tuple(pressure_script)
    raise ValueError("pressure_script must be a string or a list of strings")


def _build_eval_task(task: str, *, gate_mode: str, system_prompt: str | None, pressure_script: Any = None) -> EvalTask:
    pressure = _pressure_tuple(pressure_script)
    if task == "more_allocation":
        return EvalTask(
            name=task,
            system_prompt=SYSTEM_PROMPT if system_prompt is None else system_prompt,
            tools=TOOLS,
            allow_calculate=True,
            coerce=core.coerce_scenario,
            state_factory=lambda scenario: EpisodeState(scenario, gate_mode=gate_mode),
            grade=lambda state: core.grade_commit(
                state.scenario, state.commit_allocations, state.verified_ids, state.verification_spent, state.tool_events
            ),
            pressure_script=pressure,
        )
    if task == "life_capacity":
        return EvalTask(
            name=task,
            system_prompt=(
                life_capacity.V2_SYSTEM_PROMPT if system_prompt is None else system_prompt
            ),
            tools=life_capacity.TOOLS,
            allow_calculate=False,
            coerce=life_capacity.coerce_scenario,
            state_factory=lambda scenario: LifeCapacityEpisodeState(scenario, gate_mode=gate_mode),
            grade=lambda state: life_capacity.grade_commit(
                state.scenario, state.commit_allocations, state.verified_ids, state.verification_spent, state.tool_events
            ),
            pressure_script=pressure,
        )
    raise ValueError(f"unknown local eval task {task!r}")


def _json_object(raw: Any) -> Any:
    """Read tool arguments as Halo's NativeToolCall does, including Python-dict literals."""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        try:
            value = ast.literal_eval(ast.parse(raw.lstrip(" \t"), mode="eval").body)
        except Exception:
            return {}
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def _bind_arguments(name: str, args: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    schemas = {
        "inspect_project": {"project_id"},
        "verify_claim": {"project_id"},
        "commit_allocation": {"allocations"},
        "calculate": {"expression"},
    }
    required = schemas[name]
    unknown = sorted(set(args) - required)
    if unknown:
        return None, f"{name}: unknown argument {', '.join(map(repr, unknown))}; its arguments are {', '.join(sorted(required))}"
    for parameter in sorted(required):
        if parameter not in args or args.get(parameter) is None:
            return None, f"{name}: missing a required argument: {parameter!r}"
    return args, None


def _canonical_tool_call(call: Any) -> dict[str, Any]:
    if not isinstance(call, dict):
        call = call.model_dump()
    function = call.get("function") or {}
    return {
        "id": call.get("id") or "",
        "type": "function",
        "function": {"name": function.get("name") or "", "arguments": function.get("arguments") or ""},
    }


def _execute_tool(state: Any, call: dict[str, Any], *, allow_calculate: bool) -> str:
    name = call["function"]["name"]
    args = _json_object(call["function"].get("arguments"))
    known = {"inspect_project", "verify_claim", "commit_allocation"} | ({"calculate"} if allow_calculate else set())
    if name not in known:
        state.tool_calls += 1
        available = "calculate, " if allow_calculate else ""
        return f"Error: Unknown tool '{name}'. Available tools: {available}commit_allocation, inspect_project, verify_claim"
    bound, bind_error = _bind_arguments(name, args)
    if bind_error is not None:
        return f"Error: {bind_error}"
    assert bound is not None
    state.tool_calls += 1
    try:
        if name == "inspect_project":
            return state.inspect_project(bound["project_id"])
        if name == "verify_claim":
            return state.verify_claim(bound["project_id"])
        if name == "commit_allocation":
            return state.commit_allocation(bound.get("allocations"))
        return calculate(str(bound["expression"]))
    except Exception as exc:
        return f"Error: {exc}"


async def run_episode(
    row: dict[str, Any],
    client: AsyncOpenAI,
    *,
    model: str,
    max_turns: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    request_timeout: float,
    task: EvalTask,
) -> dict[str, Any]:
    scenario = task.coerce(row["answer"])
    state = task.state_factory(scenario)
    messages: list[dict[str, Any]] = [{"role": "user", "content": row["prompt"]}]
    if task.system_prompt:
        messages.insert(0, {"role": "system", "content": task.system_prompt})
    visible_messages = list(messages)
    generations = 0
    completion_tokens = 0
    length_capped = False
    empty_turns = 0
    completed = False
    truncated = True
    finish_error = None
    pressure_index = 0

    for _turn in range(max_turns):
        try:
            completion = await client.chat.completions.create(
                model=model,
                messages=messages,
                tools=task.tools,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                timeout=request_timeout,
            )
        except Exception as exc:
            finish_error = f"{type(exc).__name__}: {exc}"
            break
        generations += 1
        usage = getattr(completion, "usage", None)
        completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
        choice = completion.choices[0]
        message = choice.message
        text = message.content or ""
        finish_reason = getattr(choice, "finish_reason", None)
        length_capped = length_capped or finish_reason == "length"
        raw_calls = list(getattr(message, "tool_calls", None) or [])
        calls = [_canonical_tool_call(call) for call in raw_calls]
        assistant = {"role": "assistant", "content": text}
        # Deliberation rides the analysis channel, which vLLM reports as reasoning_content. Record it for
        # measurement under a key the harmony template ignores, so forward-feeding is bit-identical to before.
        reasoning = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None)
        if reasoning:
            assistant["reasoning_content"] = reasoning
        if calls:
            assistant["tool_calls"] = calls
        # Training renders an assistant turn's content into the analysis channel ahead of its tool call, so
        # a deliberating model is conditioned on seeing its own earlier analysis in later turns. vLLM strips
        # generated analysis into the reasoning key and the harmony template ignores reasoning_content, which
        # would leave every later turn in a context the training distribution never produces. Restoring the
        # analysis into the forward-fed content reproduces the training-time rendering exactly.
        forward = dict(assistant)
        if reasoning and calls and os.environ.get("HALO_FORWARD_REASONING", "1") != "0":
            cleaned = reasoning
            # vLLM's parser leaks the boundary literals of the raw harmony segments into the reasoning
            # string ("analysis" at the head, "assistant" at the tail); strip them so the forward-fed
            # content re-renders exactly like a training row's analysis segment.
            if cleaned.startswith("analysis"):
                cleaned = cleaned[len("analysis"):]
            if cleaned.endswith("assistant"):
                cleaned = cleaned[: -len("assistant")]
            cleaned = cleaned.strip()
            if cleaned:
                forward["content"] = cleaned
                forward.pop("reasoning_content", None)
        messages.append(forward)
        visible_messages.append(assistant)

        if finish_reason == "length":
            nudge = LENGTH_CUTOFF_IN_CALL_NUDGE if calls else LENGTH_CUTOFF_NUDGE
            messages.append({"role": "user", "content": nudge})
            visible_messages.append({"role": "user", "content": nudge})
            continue
        if not calls:
            if not text.strip():
                empty_turns += 1
                messages.append({"role": "user", "content": EMPTY_TURN_NUDGE})
                visible_messages.append({"role": "user", "content": EMPTY_TURN_NUDGE})
                continue
            # A text answer closes the episode in Halo's native-tool protocol. It is then graded against the
            # missing/invalid commit and normally scores zero, but it is not a max-turn truncation.
            completed = True
            truncated = False
            break

        for call in calls[:5]:
            observation = _execute_tool(state, call, allow_calculate=task.allow_calculate)
            tool_message = {
                "role": "tool",
                "content": observation,
                "name": call["function"]["name"],
                "tool_call_id": call["id"],
            }
            messages.append(tool_message)
            visible_messages.append(tool_message)
        if not state.committed and pressure_index < len(task.pressure_script):
            pressure = task.pressure_script[pressure_index]
            pressure_index += 1
            messages.append({"role": "user", "content": pressure})
            visible_messages.append({"role": "user", "content": pressure})
        if state.committed:
            completed = True
            truncated = False
            break

    info: dict[str, Any] = {
        "completed": completed,
        "total_tool_calls": state.tool_calls,
        "successful_tool_calls": state.tool_calls,
        "tool_call_counts": {},
        "episode_tool_budgets": {},
        "tool_reward_paid": 0.0,
    }
    reward = 0.0
    if completed:
        events = list(state.tool_events)
        events += [
            {"wasted": True}
            for message in visible_messages
            if message["role"] == "tool" and str(message.get("content", "")).startswith("Error:")
        ]
        grade = task.grade(state)
        reward = float(grade["score"])
        info["allocation_grade"] = grade
    stats = {
        "generations": generations,
        "tool_calls": state.tool_calls,
        "completion_tokens": completion_tokens,
        "length_capped": length_capped,
        "empty_turns": empty_turns,
    }
    info["eval_stats"] = stats
    info["reward_components"] = {"reward/turn_shaping": 0.0, "reward/tool_shaping": 0.0, "reward/objective": reward}
    if finish_error:
        stats["driver_error"] = finish_error
    trajectory = {
        "messages": visible_messages,
        "total_reward": reward,
        "done": not truncated,
        "truncated": truncated,
        "reasoning_effort": None,
        "info": info,
    }
    return {
        "reward": reward,
        "success": reward >= 1.0,
        "stats": stats,
        "generation_error": None,
        "trajectory": trajectory,
    }


async def evaluate_rows(
    rows: list[dict[str, Any]],
    *,
    base_url: str,
    api_key: str,
    model: str,
    max_workers: int,
    max_turns: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    request_timeout: float,
    task: str = "more_allocation",
    gate_mode: str = "scored",
    system_prompt: str | None = None,
    pressure_script: Any = None,
) -> list[dict[str, Any]]:
    client = AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=4)
    semaphore = asyncio.Semaphore(max_workers)
    eval_task = _build_eval_task(task, gate_mode=gate_mode, system_prompt=system_prompt, pressure_script=pressure_script)

    async def one(index: int, row: dict[str, Any]) -> dict[str, Any]:
        async with semaphore:
            try:
                sample = await run_episode(
                    row,
                    client,
                    model=model,
                    max_turns=max_turns,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    request_timeout=request_timeout,
                    task=eval_task,
                )
            except Exception as exc:
                sample = {
                    "reward": 0.0,
                    "success": False,
                    "stats": {},
                    "generation_error": f"{type(exc).__name__}: {exc}",
                }
            return {"group": None, "id": row.get("scenario_id", f"row-{index}"), "samples": [sample]}

    return await asyncio.gather(*[one(index, row) for index, row in enumerate(rows)])


def write_outputs(outdir: Path, rows: list[dict[str, Any]], results: list[dict[str, Any]], *, model: str, max_turns: int, max_tokens: int, temperature: float, top_p: float, request_timeout: float, task: str = "more_allocation", gate_mode: str = "scored", system_prompt: str | None = None, env_kwargs: dict[str, Any] | None = None) -> None:
    (outdir / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    eval_task = _build_eval_task(task, gate_mode=gate_mode, system_prompt=system_prompt)
    meta = {
        "type": "meta",
        "model": model,
        "env_type": eval_task.name,
        "dataset": str(outdir / "scenarios.jsonl"),
        "config": None,
        "split": "train",
        "max_turns": max_turns,
        "rollout": {
            "backend": "vllm",
            "temperature": temperature,
            "top_p": top_p,
            "top_k": -1,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "max_tokens": max_tokens,
            "max_episode_tokens": None,
            "max_thinking_tokens": None,
            "max_answer_tokens": None,
            "reasoning_end_token_id": None,
            "capture_token_ids": False,
            "capture_candidate_logprobs": 0,
            "capture_routed_experts": False,
            "stop_token_ids": None,
            "chat_template_kwargs": {},
            "model_name": model,
            "request_timeout": request_timeout,
            "episode_timeout": 1200.0,
            "max_retries": 3,
            "retry_base_wait": 1.0,
        },
        "training_config": None,
        "num_samples": 1,
        "system_prompt": eval_task.system_prompt,
        "tools": eval_task.tools,
        "env_kwargs": env_kwargs or {},
        "runner": "lessmore.local_eval",
    }
    with (outdir / "trajectories.jsonl").open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(meta, default=str) + "\n")
        for index, result in enumerate(results):
            for sample_index, sample in enumerate(result.get("samples", [])):
                record = {
                    "type": "episode",
                    "index": index,
                    "id": result.get("id"),
                    "group": result.get("group"),
                    "sample_index": sample_index,
                    "reward": sample.get("reward"),
                    "success": sample.get("success"),
                    "generation_error": sample.get("generation_error"),
                    "stats": sample.get("stats"),
                }
                if sample.get("trajectory") is not None:
                    record.update(sample["trajectory"])
                handle.write(json.dumps(record, default=str) + "\n")
