"""Observations only. All offsets are monotonic milliseconds within one reply."""
from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)
PREFIX = "reply_timing "
_active = contextvars.ContextVar("reply_timing_attempt", default=None)


def ms(start, end):
    return None if start is None or end is None else round((end - start) * 1000, 3)


def union(intervals):
    total = 0.0
    right = None
    for start, end in sorted(intervals):
        total += max(0, end - (start if right is None else max(start, right)))
        right = end if right is None else max(right, end)
    return total


def exception_outcome(exc):
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return "timeout"
    if isinstance(exc, asyncio.CancelledError):
        return "cancelled"
    return "failed"


@dataclass
class Span:
    start: float = field(default_factory=time.monotonic)
    finish: tuple | None = None
    tool_name: str | None = None

    def close(self, outcome):
        self.finish = (time.monotonic(), outcome)


@dataclass
class Attempt:
    reply_id: str
    number: int
    reason: str
    start: float = field(default_factory=time.monotonic)
    end: float | None = None
    completed: bool = False
    outcome: str = "no_send"
    validation_ms: float | None = None
    provider: list = field(default_factory=list)
    tool: list = field(default_factory=list)

    def report(self, origin):
        spans = {}
        tool_intervals = []
        incomplete_tool = False
        for kind in ("provider", "tool"):
            spans[kind] = []
            for span in getattr(self, kind):
                finish = span.finish
                end, outcome = finish if finish else (None, "unobserved_end")
                spans[kind].append({"start_ms": ms(origin, span.start), "duration_ms": ms(span.start, end),
                                    "outcome": outcome})
                if kind == "tool":
                    spans[kind][-1]["name"] = span.tool_name
                    if end is None:
                        incomplete_tool = True
                    else:
                        tool_intervals.append((span.start, end))
        generation = self.completed and self.reason != "chain_decision"
        tool_time = union(tool_intervals)
        return {"n": self.number, "reason": self.reason, "outcome": self.outcome,
                "start_ms": ms(origin, self.start), "elapsed_ms": ms(self.start, self.end),
                "draft_complete_ms": ms(self.start, self.end) if generation else None,
                "tool_union_ms": round(tool_time * 1000, 3) if tool_intervals and not incomplete_tool else None,
                "non_tool_ms": round((self.end - self.start - tool_time) * 1000, 3)
                if generation and not incomplete_tool else None,
                "validation_ms": self.validation_ms, **spans}


def start_span(kind, tool_name=None):
    attempt = _active.get()
    if attempt is not None:
        span = Span(tool_name=tool_name)
        getattr(attempt, kind).append(span)
        return span
    return None


def provider_join():
    attempt = _active.get()
    return f" reply_turn={attempt.reply_id} attempt={attempt.number}" if attempt is not None else ""


async def generate(timing, reason, work):
    if timing is None:
        return await work
    if reason in ("ban_retry", "validation_retry"):
        timing.attempts[-1].outcome = "retried"
    attempt = Attempt(timing.id, len(timing.attempts) + 1, reason)
    timing.attempts.append(attempt)
    token = _active.set(attempt)
    try:
        result = await work
        if reason == "chain_decision":
            attempt.outcome = "continue" if result else "stop"
        elif result.text:
            attempt.completed = True
            attempt.outcome = "draft"
        else:
            attempt.outcome = "quiet"
        if attempt.outcome in ("quiet", "stop"):
            final_call = attempt.provider[-1].finish if attempt.provider else None
            if final_call and final_call[1] in ("failed", "timeout"):
                attempt.outcome = final_call[1]
        return result
    except BaseException as exc:
        attempt.outcome = exception_outcome(exc)
        raise
    finally:
        attempt.end = time.monotonic()
        _active.reset(token)


def suppressed(timing):
    if timing is not None:
        timing.attempts[-1].outcome = "suppressed"


@contextmanager
def validation(timing):
    start = time.monotonic() if timing is not None else None
    try:
        yield
    finally:
        if timing is not None:
            timing.attempts[-1].validation_ms = ms(start, time.monotonic())


@dataclass
class ReplyTiming:
    received: float | None = None
    ready: float = field(default_factory=time.monotonic)
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    requested: float | None = None
    acquired: float | None = None
    decision: float | None = None
    sent: float | None = None
    send_errors: int = 0
    attempts: list = field(default_factory=list)

    def decide(self):
        if self.decision is None:
            self.decision = time.monotonic()

    def sent_chunk(self):
        if self.sent is None:
            self.sent = time.monotonic()
        if self.attempts:
            attempt = self.attempts[-1]
            attempt.outcome = "partial_failure" if attempt.outcome in ("partial_failure", "send_failed") else "sent"

    def send_failed(self):
        self.send_errors += 1
        if self.attempts:
            attempt = self.attempts[-1]
            attempt.outcome = "partial_failure" if attempt.outcome in ("sent", "partial_failure") else "send_failed"

    def emit(self, outcome=None):
        last = self.attempts[-1].outcome if self.attempts else None
        if outcome is None:
            if self.sent is not None:
                outcome = "partial_failure" if self.send_errors else "sent"
            elif self.send_errors:
                outcome = "failed"
            elif last in ("quiet", "failed", "timeout"):
                outcome = last
            else:
                outcome = "no_send"
        origin = self.ready if self.received is None else self.received
        record = {"version": 1, "turn": self.id, "outcome": outcome,
                  "received_to_ready_ms": ms(self.received, self.ready),
                  "ready_to_lock_request_ms": ms(self.ready, self.requested),
                  "lock_wait_ms": ms(self.requested, self.acquired),
                  "decision_to_first_send_ms": ms(self.decision, self.sent),
                  "send_errors": self.send_errors, "attempts": [a.report(origin) for a in self.attempts]}
        logger.info("%s%s", PREFIX, json.dumps(record, separators=(",", ":")))


def parse_line(line):
    """Read a record from the normal application handler, never from another logger's text."""
    fields = line.split(" ", 4)
    if len(fields) != 5 or fields[2:4] != ["INFO", "discord_agent.reply_timing:"] or not fields[4].startswith(PREFIX):
        return None
    row = json.loads(fields[4][len(PREFIX):])
    if row["version"] != 1 or not isinstance(row["turn"], str) or not isinstance(row["attempts"], list):
        raise ValueError("invalid reply timing record")
    return row
