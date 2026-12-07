"""Send-time supersession: does the batch of messages that arrived while a
reply was being generated correct a schedule claim the draft relies on?

Deterministic, no model call (queue-phase design, agreed 2026-12-06/07):
- Judged on the delta set as a BATCH, per event: the messages together may
  state the corrected schedule even when no single one of them does.
- A correction is clear only when the batch yields a complete alternative
  claim for the event (one weekday and one clock time) that differs from
  the draft's claim. Partial or self-contradictory batches are ambiguous.
- Ambiguity defaults to sending the draft unchanged. A clear correction
  regenerates ONCE, with the correcting message ids recorded; it never
  silently drops the reply, and a draft that already used its regeneration
  is always sent.

Schedule claims use the validator's strict clause shape (single-word
subject, event verb, weekday/clock), precision over recall: prose that does
not match the shape states no claim here.

This module has no callers yet. The fixtures in the selftest pin the
contract; the queue/worker gate wires it into the send path later.
"""
from __future__ import annotations

from dataclasses import dataclass

from .validate import (
    _CLOCK_RE,
    _SCHEDULE_CLAUSE,
    _WEEKDAY_RE,
    _clock_norm,
    _schedule_evidence,
)


@dataclass(frozen=True)
class Decision:
    action: str  # "send" or "regenerate"
    correcting_ids: tuple = ()
    subject: str | None = None


def _claims(text: str) -> dict[str, tuple[frozenset, frozenset]]:
    """{subject: (weekdays, clocks)} from the strict schedule clauses in a
    text. Coordinated values in one clause all belong to that clause's
    subject."""
    out: dict[str, tuple[set, set]] = {}
    for clause in _schedule_evidence(text or ""):
        m = _SCHEDULE_CLAUSE.fullmatch(clause.strip().rstrip(".!"))
        if not m:
            continue
        subject = m.group(1).lower()
        if subject in {"it", "that", "this", "they"}:
            continue
        days = {d.lower() for d in _WEEKDAY_RE.findall(clause)}
        clocks = set()
        for token in _CLOCK_RE.findall(clause):
            norm = _clock_norm(token)
            if norm is not None:
                clocks.add(norm)
        if not days and not clocks:
            continue
        old_days, old_clocks = out.get(subject, (set(), set()))
        out[subject] = (old_days | days, old_clocks | clocks)
    return {s: (frozenset(d), frozenset(c)) for s, (d, c) in out.items()}


def supersession_decision(draft: str, delta, already_regenerated: bool = False) -> Decision:
    """Decide whether the delta batch supersedes the draft's premise.

    `delta` entries carry .id, .user and .content, in arrival order.
    """
    if already_regenerated:
        return Decision("send")
    draft_claims = _claims(draft)
    if not draft_claims:
        return Decision("send")
    batch: dict[str, tuple[set, set]] = {}
    contributors: dict[str, list] = {}
    for entry in delta or []:
        for subject, (days, clocks) in _claims(entry.content).items():
            old_days, old_clocks = batch.get(subject, (set(), set()))
            batch[subject] = (old_days | days, old_clocks | clocks)
            contributors.setdefault(subject, []).append(entry.id)
    for subject, (d_days, d_clocks) in draft_claims.items():
        if subject not in batch:
            continue
        b_days, b_clocks = batch[subject]
        complete = len(b_days) == 1 and len(b_clocks) == 1
        differs = (b_days and b_days != d_days) or (b_clocks and b_clocks != d_clocks)
        if complete and differs:
            return Decision("regenerate", tuple(contributors[subject]), subject)
    return Decision("send")
