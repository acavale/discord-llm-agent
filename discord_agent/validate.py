"""Deterministic draft validation: scan a generated reply for claims the
transcript does not support.

Three narrow checks, precision over recall:
- person: a name the draft credits with speech or thought (said / thinks /
  wants / ...) who never spoke in the transcript window.
- time: the draft asserts a clock time or a weekday while the transcript
  contains no clock time and no weekday at all.
- quote: a quoted span of 4+ words that appears nowhere in the transcript.

Stage 1 is shadow-only: callers log the violations and send the draft
unchanged. Enforcement (regenerate once, then a fallback) comes later, once
the shadow rates on live traffic are known.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Violation:
    kind: str
    detail: str


_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_CLOCK_RE = re.compile(r"\b\d{1,2}:\d{2}(?:\s*[ap]m)?\b|\b\d{1,2}\s*[ap]m\b", re.IGNORECASE)
_WEEKDAY_RE = re.compile(r"\b(?:" + "|".join(_WEEKDAYS) + r")\b", re.IGNORECASE)
_NAME_VERB_RE = re.compile(
    r"\b([a-z][a-z0-9_]{1,24})\s+(?:just\s+)?"
    r"(said|says|told|asked|thinks|thought|wants|wanted|mentioned|claimed|posted)\b",
    re.IGNORECASE,
)
_NEGATION_BEFORE_RE = re.compile(
    r"\b(hasn'?t|haven'?t|never|didn'?t|doesn'?t|don'?t|isn'?t|aren'?t|not|no)\b", re.IGNORECASE)
_QUOTE_RE = re.compile(r'"([^"]{10,})"|“([^”]{10,})”')
_NON_NAME = frozenset({
    "it", "he", "she", "they", "we", "you", "that", "this", "what", "who",
    "anyone", "everyone", "someone", "nobody", "anybody", "everybody",
    "there", "here", "one", "all", "both", "each", "op", "bot",
    "update", "patch", "post", "thread", "channel", "news",
})


def _norm_words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower()).split()


def find_violations(text: str, entries, extra_names=()) -> list[Violation]:
    """Violations in `text` against the transcript `entries` (objects with
    .user and .content). Pure and deterministic: no I/O, no model."""
    draft = text or ""
    if not draft.strip():
        return []
    speakers = {(e.user or "").lower() for e in entries} | {n.lower() for n in extra_names}
    transcript = "\n".join(e.content or "" for e in entries)
    out: list[Violation] = []

    seen_people: set[str] = set()
    for m in _NAME_VERB_RE.finditer(draft):
        name = m.group(1).lower()
        if name in _NON_NAME or name in speakers or name in seen_people:
            continue
        window = draft[max(0, m.start() - 30):m.start()]
        if _NEGATION_BEFORE_RE.search(window):
            continue
        seen_people.add(name)
        out.append(Violation("person", f"{name} {m.group(2).lower()}"))

    draft_temporal = _CLOCK_RE.search(draft) or _WEEKDAY_RE.search(draft)
    if draft_temporal and not (_CLOCK_RE.search(transcript) or _WEEKDAY_RE.search(transcript)):
        out.append(Violation("time", draft_temporal.group(0)))

    transcript_text = " ".join(_norm_words(transcript))
    for m in _QUOTE_RE.finditer(draft):
        span = m.group(1) or m.group(2) or ""
        words = _norm_words(span)
        if len(words) < 4:
            continue
        probe = " ".join(words[:6])
        if probe not in transcript_text:
            out.append(Violation("quote", probe))

    return out
