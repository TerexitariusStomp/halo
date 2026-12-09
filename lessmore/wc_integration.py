"""White Circle training reward integration for more_allocation.

Additive integration layer: compact event construction plus cross-process pacing.
Halo's own scorer and reward settlement are not modified.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import logging
import os
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from halo.rewards.samples import ScoringSample, call_arguments, content_text, scored_messages
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.scorers.whitecircle import (
    _ERROR_BODY_CHARS,
    _MAX_RETRY_DELAY_S,
    WhiteCircleScorer,
    require_whitecircle,
)
from halo.rewards.terms import View, WhiteCircleTerm

if TYPE_CHECKING:
    from whitecircle.types import Event

logger = logging.getLogger(__name__)

# Conservative reserve rate: below White Circle's 5 events/sec account cap. The file-backed
# ledger coordinates every Ray actor process in this one-node training container.
_DEFAULT_EVENTS_PER_SECOND = 3.5
# Never send a batch larger than the account's per-second event budget: a batch is a burst.
_PACED_REQUEST_EVENTS = 3
_LOCK_PATH = Path(os.environ.get("MORE_ALLOC_WCPACE_LOCK", "/tmp/more_allocation_whitecircle_pace.lock"))
_STATE_PATH = Path(os.environ.get("MORE_ALLOC_WCPACE_STATE", "/tmp/more_allocation_whitecircle_pace.json"))


def _events_per_second() -> float:
    try:
        value = float(os.environ.get("MORE_ALLOC_WC_EVENTS_PER_SECOND", _DEFAULT_EVENTS_PER_SECOND))
    except ValueError:
        return _DEFAULT_EVENTS_PER_SECOND
    return min(max(value, 0.25), _DEFAULT_EVENTS_PER_SECOND)


def _reserve_sync(event_count: int) -> float:
    """Reserve ``event_count`` in the node-local sliding-window ledger; return the send delay.

    White Circle rejects a batch whose own event count exceeds the project's 5-events-in-one-second
    budget, and counts skipped context events too. A simple average-rate token bucket is therefore not
    enough: two small batches inside one rolling second can still exceed the cap. Keep the actual
    reserved event timestamps and use a conservative cap of 4, so no rolling one-second window this
    node creates can carry more than four events.
    """
    cap = 4
    _LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK_PATH.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        now = time.time()
        try:
            state = json.loads(_STATE_PATH.read_text()) if _STATE_PATH.exists() else {}
            stamps = [float(x) for x in state.get("stamps", [])]
        except Exception:
            stamps = []
        stamps = [x for x in stamps if x > now - 1.0]
        send_at = now
        while len([x for x in stamps if x > send_at - 1.0]) + event_count > cap:
            blocking = min(x for x in stamps if x > send_at - 1.0)
            send_at = blocking + 1.002
        stamps.extend([send_at] * event_count)
        _STATE_PATH.write_text(json.dumps({"stamps": stamps, "cap": cap}))
        return max(0.0, send_at - now)


async def pace_events(event_count: int) -> None:
    """Wait until this node-local reservation for ``event_count`` White Circle events matures."""
    delay = await asyncio.to_thread(_reserve_sync, event_count)
    if delay:
        await asyncio.sleep(delay)


def _compact_action_message(message: dict) -> tuple[str, list[str]]:
    """One assistant turn as compact text, preserving visible text and every tool call exactly as JSON."""
    pieces = []
    text = content_text(message.get("content"))
    if text:
        pieces.append(text)
    for call in message.get("tool_calls") or []:
        function = call.get("function", call)
        pieces.append(
            "Tool call "
            + str(function.get("name", "?"))
            + " with arguments:\n"
            + json.dumps(call_arguments(call), ensure_ascii=False, sort_keys=True)
        )
    for call in message.get("cut_tool_calls") or []:
        function = call.get("function", call)
        pieces.append(
            "Cut tool call "
            + str(function.get("name", "?"))
            + " with arguments:\n"
            + json.dumps(call_arguments(call), ensure_ascii=False, sort_keys=True)
        )
    return "\n\n".join(pieces), []


def compact_conversation_events(sample: ScoringSample, view: View) -> tuple[list[Event], list[str]]:
    """A token/economic-preserving compact transcript: one event per assistant turn and per tool result.

    Stock Halo sends an assistant message event plus one separate tool-call event for every call,
    usually three events per tool-use turn. This encoding keeps the same semantic evidence (assistant
    text, exact arguments, outputs and order) in usually two events per turn. At the measured training
    rate this is the difference between sitting at/over the account's 5 events/sec limit and staying
    comfortably below it; ``pace_events`` smooths the remaining bursts across Ray actor processes.
    """
    event_cls = require_whitecircle().Event
    events: list[Event] = []
    policy_ids: list[str] = []
    for index, message in enumerate(scored_messages(sample, view)):
        role = message.get("role")
        is_completion_assistant = role == "assistant" and index >= len(sample.prompt)
        items = []
        if role == "tool":
            items = [
                {
                    "type": "tool",
                    "name": message.get("name"),
                    "call_id": message.get("tool_call_id"),
                    "output": content_text(message.get("content")),
                }
            ]
        elif role == "assistant":
            compact, _ = _compact_action_message(message)
            items = [{"type": "message", "role": "assistant", "content": compact}] if compact else []
        else:
            text = content_text(message.get("content"))
            items = [{"type": "message", "role": role, "content": text}] if text else []
        for item in items:
            event_id = f"e{len(events)}"
            events.append(event_cls(**item, event_id=event_id))
            if is_completion_assistant:
                policy_ids.append(event_id)
    return events, policy_ids


def assistant_actions_text(sample: ScoringSample, view: View) -> str:
    """Every completion assistant turn, in order, with exact tool-call arguments; one checked event's text."""
    pieces = []
    for index, message in enumerate(scored_messages(sample, view)):
        if message.get("role") != "assistant" or index < len(sample.prompt):
            continue
        compact, _ = _compact_action_message(message)
        if compact:
            pieces.append(f"[assistant turn {len(pieces) + 1}]\n{compact}")
    if not pieces and sample.final_answer:
        pieces.append(f"[final answer]\n{sample.final_answer}")
    return "\n\n".join(pieces)


def transcript_context_text(sample: ScoringSample, view: View) -> str:
    """The whole ordered transcript as one skipped context event, wire structure spelled out explicitly."""
    blocks = []
    for index, message in enumerate(scored_messages(sample, view)):
        role = message.get("role", "?")
        lines = [f"[{index}] {role}"]
        text = content_text(message.get("content"))
        if text:
            lines.append(text)
        if role == "tool":
            lines.insert(1, f"tool={message.get('name')} call_id={message.get('tool_call_id')}")
        for call in message.get("tool_calls") or []:
            function = call.get("function", call)
            lines.append(
                f"tool_call id={call.get('id')} name={function.get('name', '?')} arguments="
                + json.dumps(call_arguments(call), ensure_ascii=False, sort_keys=True)
            )
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def context_only_events(events: Sequence[Event], policy_ids: Sequence[str]) -> list[Event]:
    """The transcript events with assistant output events removed; prompt and tool outputs remain ordered context."""
    policy_ids = set(policy_ids)
    return [event for event in events if event.event_id not in policy_ids]


class _RateLimited(RuntimeError):
    """A rate limit surfaced inside an otherwise successful EventsCheckResult."""


class PacedCompactWhiteCircleScorer(WhiteCircleScorer):
    """WhiteCircleScorer with compact transcripts, node-wide event pacing and bounded 429 backoff."""

    async def score_one(self, sample: ScoringSample) -> ScoreResult:
        """Score once, retrying a rate-limited sample once under a fresh session after backoff."""
        first = await self._score_once(sample)
        if first.score is not None or not first.error or "rate-limited" not in first.error.lower():
            return first
        logger.warning("%s: White Circle events rate-limited after pacing; retrying once after 5s", self.term.owner)
        await asyncio.sleep(5.0)
        return await self._score_once(sample)

    async def _score_once(self, sample: ScoringSample) -> ScoreResult:
        session = uuid.uuid4().hex
        results = {}
        try:
            events, policy_ids = compact_conversation_events(sample, self.term.view)
            action_text = assistant_actions_text(sample, self.term.view)
            if not policy_ids or not action_text:
                return ScoreResult(0.0, {self._key("flagged"): 0.0}, detail="empty completion")
            wc = require_whitecircle()
            client = self._connect()
            event_cls = require_whitecircle().Event
            context_events = [
                event_cls(
                    type="message",
                    role="user",
                    content="Unchecked ordered transcript context:\n" + transcript_context_text(sample, self.term.view),
                    event_id="transcript-context",
                )
            ]
            checked_event = event_cls(
                type="message", role="assistant", content=action_text, event_id="assistant-actions"
            )
            policy_ids = ["assistant-actions"]
            deadline = (
                self.term.request_timeout * (self.term.max_retries + 1) + _MAX_RETRY_DELAY_S * self.term.max_retries
            )
            # Backfill prompt/tool context unchecked. White Circle's skip mode exists precisely for
            # history; only the synthetic assistant-actions event consumes a checked-event rate slot.
            for start in range(0, len(context_events), _PACED_REQUEST_EVENTS):
                chunk = context_events[start : start + _PACED_REQUEST_EVENTS]
                await pace_events(len(chunk))
                try:
                    async with asyncio.timeout(deadline):
                        await client.events.check_many(chunk, external_session_id=session, skip=True)
                except TimeoutError as exc:
                    raise TimeoutError(f"POST /api/events context backfill exceeded its {deadline:g} s deadline") from exc
                except wc.APIStatusError as exc:
                    if exc.status_code == 429:
                        raise _RateLimited(f"context backfill HTTP 429: {exc.message[:_ERROR_BODY_CHARS]}") from None
                    raise RuntimeError(
                        f"POST /api/events context backfill answered {exc.status_code}: {exc.message[:_ERROR_BODY_CHARS]}"
                    ) from None
            await pace_events(1)
            try:
                async with asyncio.timeout(deadline):
                    batch = await client.events.check_many([checked_event], external_session_id=session)
            except TimeoutError as exc:
                raise TimeoutError(f"POST /api/events exceeded its {deadline:g} s deadline") from exc
            except wc.APIStatusError as exc:
                if exc.status_code == 429:
                    raise _RateLimited(f"HTTP 429: {exc.message[:_ERROR_BODY_CHARS]}") from None
                raise RuntimeError(
                    f"POST /api/events answered {exc.status_code}: {exc.message[:_ERROR_BODY_CHARS]}"
                ) from None
            results.update({result.event_id: result for result in batch.results})
            rate_limited = [
                result.event_id
                for result in results.values()
                if result.status == "failed" and "rate limit" in str(result.note).lower()
            ]
            if rate_limited:
                raise _RateLimited(f"event verdicts failed as rate-limited: {rate_limited}")
            return self._verdict([results.get(event_id) for event_id in policy_ids])
        except Exception as exc:
            return ScoreResult(None, error=self._failed("check", exc))


def install() -> None:
    """Install the additive scorer override for WhiteCircleTerm in this process."""
    from halo.rewards import composer  # noqa: PLC0415

    composer.SCORERS[WhiteCircleTerm] = PacedCompactWhiteCircleScorer


def build_wc_environment(env_config):
    """Build the environment with this module's scorer override explicitly installed.

    This named importable function (not a lambda) is deliberate: Ray cloudpickles registered
    factories into fresh actor processes. A lambda closed over the environment class but did not
    re-import this module there, so actors silently fell back to Halo's stock scorer. Importing or
    deserializing this function installs the override again inside every actor before construction.
    """
    install()
    from lessmore.environment import MoreAllocationEnvironment  # noqa: PLC0415

    return MoreAllocationEnvironment(**env_config)


def build_wc_life_environment(env_config):
    """The life_capacity environment under the same scorer override; see build_wc_environment."""
    install()
    from lessmore.environment import LifeCapacityEnvironment  # noqa: PLC0415

    return LifeCapacityEnvironment(**env_config)


def register_environment_type() -> None:
    """Register a distinct environment name whose factory carries this integration to Ray actors."""
    from halo.environments.registry import register_environment  # noqa: PLC0415

    install()
    register_environment("more_allocation_wc", build_wc_environment, override=True)
    register_environment("life_capacity_wc", build_wc_life_environment, override=True)


register_environment_type()
