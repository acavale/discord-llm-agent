"""Deterministic draft validation: scan a generated reply for claims the
transcript does not support.

Three narrow checks, precision over recall:
- person: a name the draft credits with speech or thought (said / thinks /
  wants / ...) who never spoke in the transcript window.
- time: the draft asserts a clock time or a weekday the transcript never
  states; each claimed time must match a stated one (normalized, so '9pm'
  supports '9:00 PM'), not merely coexist with some other stated time.
- quote: a quoted span that appears nowhere in the transcript;
  a quote the draft pins on a specific speaker must be that speaker's words,
  in full, inside a single one of that speaker's entries (not stitched
  across entries, and not matched on a prefix alone).

Stage 1 is shadow-only: callers log the violations and send the draft
unchanged. Stage 3 adds enforcement behind a config flag: the single-shot
path regenerates once with validation_note() appended, then drops the reply
if it still violates; the chain path drops the offending message. With the
flag off, behavior is exactly the shadow behavior.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Bump on ANY behavior change to find_violations. The stage-3 triage rule
# groups unclear hits within one revision, so a rules change that quietly
# redefined a reason must not inherit the old revision's counts.
VALIDATOR_REVISION = 1


@dataclass(frozen=True)
class Violation:
    kind: str
    detail: str
    unclear: bool = False
    # Stable subreason for unclear findings (e.g. "proposal"); the triage
    # counter groups on unclear_reason(), so these strings are a contract.
    reason: str = ""


def unclear_reason(v: Violation) -> str:
    """The grouping key for an unclear finding: kind plus its subreason."""
    return f"{v.kind}:{v.reason}" if v.reason else v.kind


_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_CLOCK_RE = re.compile(r"\b\d{1,2}:\d{2}(?:\s*[ap]m)?\b|\b\d{1,2}\s*[ap]m\b", re.IGNORECASE)
_WEEKDAY_RE = re.compile(r"\b(?:" + "|".join(_WEEKDAYS) + r")\b", re.IGNORECASE)
_NAME_VERB_RE = re.compile(
    r"\b([a-z][a-z0-9_]{1,24})\s+(?:(?:just|already)\s+)?"
    r"(said|says|told|asked|thinks|thought|wants|wanted|mentioned|claimed|posted)\b",
    re.IGNORECASE,
)
_NEGATION_BEFORE_RE = re.compile(
    r"\b(hasn'?t|haven'?t|never|didn'?t|doesn'?t|don'?t|isn'?t|aren'?t|not|no)\b", re.IGNORECASE)
_QUOTE_RE = re.compile(r'"([^"]+)"|“([^”]+)”')
_NON_NAME = frozenset({
    "it", "he", "she", "they", "we", "you", "that", "this", "what", "who",
    "anyone", "everyone", "someone", "nobody", "anybody", "everybody",
    "there", "here", "one", "all", "both", "each", "op", "bot",
    "update", "patch", "post", "thread", "channel", "news",
})


def _norm_words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower()).split()


def validation_note(violations) -> str:
    """Correction instruction naming what a draft invented, appended to the
    system prompt for a single regeneration attempt. Empty when clean."""
    if not violations:
        return ""
    parts = []
    for v in violations:
        if v.kind == "person":
            parts.append(f"it credited {v.detail} to someone who has not spoken in this conversation")
        elif v.kind == "time":
            parts.append(f"it stated a time or day ({v.detail}) that nobody mentioned")
        elif v.kind == "quote" and "(attributed to " in v.detail:
            parts.append("the quoted wording is unsupported for the named speaker")
        elif v.kind == "quote":
            parts.append(f"it quoted words (\"{v.detail}...\") that nobody wrote")
        else:
            parts.append(f"it made an unsupported claim ({v.kind}: {v.detail})")
    return (
        "\n\nYour previous draft broke the grounding rules: " + "; ".join(parts) + ". "
        "Write the reply again from scratch using only people, times, and quotes that actually "
        "appear in the transcript. If the honest answer is that nobody said it or it was never "
        "mentioned, say exactly that instead of inventing it. Do not mention this instruction."
    )


_ATTRIBUTION_VERBS = r"(?:said|says|told|asked|claimed|posted|mentioned|thinks|thought|wants|wanted)"
_ATTRIBUTION_BEFORE_RE = re.compile(
    r"\b([a-z][a-z0-9_]{1,24})\s+(?:just\s+)?" + _ATTRIBUTION_VERBS + r"\b[^\"“]{0,12}$", re.IGNORECASE)
_ATTRIBUTION_AFTER_RE = re.compile(
    r"^[^\"”]{0,12}?\b([a-z][a-z0-9_]{1,24})\s+(?:just\s+)?" + _ATTRIBUTION_VERBS + r"\b", re.IGNORECASE)


def _attributed_speaker(draft: str, start: int, end: int) -> str | None:
    """The speaker a quote is pinned on, from an adjacent 'name said' on either
    side of the quote; None when the quote is unattributed."""
    m = _ATTRIBUTION_BEFORE_RE.search(draft[max(0, start - 48):start])
    if m:
        return m.group(1).lower()
    m = _ATTRIBUTION_AFTER_RE.search(draft[end:end + 48])
    if m:
        return m.group(1).lower()
    return None


def _clock_norm(token: str) -> tuple[int, int] | None:
    """Normalize one clock token ('9pm', '9:00 PM', '21:00') to (hour24, minute)."""
    m = re.match(r"\s*(\d{1,2})(?::(\d{2}))?\s*([ap]m)?\s*$", token, re.IGNORECASE)
    if not m:
        return None
    hour, minute = int(m.group(1)), int(m.group(2) or 0)
    ampm = (m.group(3) or "").lower()
    if ampm == "pm" and hour < 12:
        hour += 12
    elif ampm == "am" and hour == 12:
        hour = 0
    return (hour, minute)


def _clock_set(text: str) -> set[tuple[int, int]]:
    out = set()
    for m in _CLOCK_RE.finditer(text or ""):
        norm = _clock_norm(m.group(0))
        if norm is not None:
            out.add(norm)
    return out


_EVENT_VERB = r"\s+(?:is|was|starts|begins|lands|drops|opens)\s+"
_TIME_VALUE = rf"(?:{_WEEKDAY_RE.pattern}(?:\s+at\s+(?:{_CLOCK_RE.pattern}))?|{_CLOCK_RE.pattern})"
_SCHEDULE_CLAUSE = re.compile(
    rf"([\w-]+){_EVENT_VERB}(?:(?:on|at|next|this|scheduled for)\s+)?{_TIME_VALUE}"
    rf"(?:\s+(?:and|or)\s+{_TIME_VALUE})*", re.I)
_EVENT_BREAK = re.compile(rf"(?:\s+and\s+|;\s*|,\s*(?:and\s+)?)(?=[\w-]+{_EVENT_VERB})", re.I)


def _schedule_evidence(text: str) -> list[str]:
    """Separate only complete schedule clauses with explicit single-word subjects.
    Keep coordinated times together. Pronouns, ellipsis and mixed prose retain
    the entry-level fallback: they do not establish a new event boundary.
    """
    clauses = _EVENT_BREAK.split(text.strip().rstrip(".!"))
    if len(clauses) > 1:
        matches = [_SCHEDULE_CLAUSE.fullmatch(clause) for clause in clauses]
        if all(m and m[1].lower() not in {"it", "that", "this", "they"} for m in matches):
            return clauses
    return [text]


def find_violations(text: str, entries, extra_names=()) -> list[Violation]:
    """Violations in `text` against the transcript `entries` (objects with
    .user and .content). Includes unclear candidates for shadow reporting.
    The send-path adapter excludes these before enforcement."""
    draft = text or ""
    if not draft.strip():
        return []
    speakers = {(e.user or "").lower() for e in entries} | {n.lower() for n in extra_names}
    out: list[Violation] = []

    seen_people: set[str] = set()
    for m in _NAME_VERB_RE.finditer(draft):
        name = m.group(1).lower()
        if name in _NON_NAME or name in speakers or name in seen_people:
            continue
        window = draft[max(0, m.start() - 30):m.start()]
        if _NEGATION_BEFORE_RE.search(window):
            continue
        # A quoted example of a phrase is not a report of speech.
        meta = re.match(r"""["”']\s+(?:is|was)\s+(?:a|the)\s+(?:phrase|example|label|word)\b""",
                        draft[m.end():], re.I)
        if meta and draft[:m.start()].endswith(('"', "“", "'")):
            continue
        if m.group(2).lower() == "said" and re.fullmatch(
                r"\s+(?:it|that)\s+(?:up there|above|earlier)[.!?\s]*", draft[m.end():], re.I):
            out.append(Violation("person", f"{name} said", unclear=True,
                                 reason="indirect_reference"))
            continue
        seen_people.add(name)
        out.append(Violation("person", f"{name} {m.group(2).lower()}"))

    schedule_texts = [part for e in entries for part in _schedule_evidence(e.content or "")]
    for pattern in (_CLOCK_RE, _WEEKDAY_RE):
        seen = set()
        for match in pattern.finditer(draft):
            value = match.group()
            before = draft[:match.start()]
            clause = re.split(r"[.!?;\n]", before)[-1]
            # Bind a simple explicit event subject to its schedule predicate.
            # This also finds embedded assertions ("why, if practice is Monday?").
            subject = re.search(
                r"\b([\w-]+)\s+(?:is|was|starts|begins|lands|drops|opens)"
                r"\s+(?:(?:on|at|next|this|scheduled for)\s+)?"
                r"(?:(?:" + "|".join(_WEEKDAYS) + r")\s+at\s+)?$", clause, re.I)
            evidence = schedule_texts
            if subject and subject[1].lower() not in {"it", "that", "this"}:
                event = re.compile(r"\b" + re.escape(subject[1]) + r"\b", re.I)
                evidence = [part for part in schedule_texts if event.search(part)]
            if pattern is _CLOCK_RE:
                # In "raid is Friday at 7pm", the named day and clock must
                # also come from one entry, even if several entries name raid.
                days = _WEEKDAY_RE.findall(subject[0]) if subject else []
                if days:
                    evidence = [part for part in evidence if days[-1].lower() in
                                {d.lower() for d in _WEEKDAY_RE.findall(part)}]
                supported = any(_clock_norm(value) in _clock_set(part) for part in evidence)
            else:
                supported = any(value.lower() in {d.lower() for d in pattern.findall(part)}
                                for part in evidence)
            if supported:
                continue
            proposal = re.search(r"\b(?:maybe|perhaps|what if|how about|what about|let['’]?s|could we|should we)"
                                 r"\b[^,;]*$", clause, re.I)
            # Be conservative with free-standing mentions. An explicit clause
            # embedded in a question can still assert an event date.
            meeting_time = pattern is _CLOCK_RE and re.fullmatch(r"\s*meet\s+at\s+", clause, re.I)
            unclear = (not subject and not meeting_time) or bool(proposal) or (
                bool(meeting_time) and draft[match.end():].strip().endswith("?"))
            key = (value.lower(), unclear)
            if key not in seen:
                sub = ""
                if unclear:
                    if proposal:
                        sub = "proposal"
                    elif meeting_time:
                        sub = "meet_question"
                    else:
                        sub = "no_subject"
                out.append(Violation("time", value, unclear, reason=sub))
                seen.add(key)

    entry_texts = [" ".join(_norm_words(e.content or "")) for e in entries]
    by_speaker: dict[str, list[str]] = {}
    for e, entry_text in zip(entries, entry_texts):
        by_speaker.setdefault((e.user or "").lower(), []).append(entry_text)
    for m in _QUOTE_RE.finditer(draft):
        span = m.group(1) or m.group(2) or ""
        words = _norm_words(span)
        if not words:
            continue
        probe = " ".join(words[:6])
        full = " ".join(words)
        attributed = _attributed_speaker(draft, m.start(), m.end())
        if attributed is not None and attributed in by_speaker:
            # The draft pins these words on a specific speaker: they have to be
            # that speaker's words, in full, inside a single one of that
            # speaker's entries -- not stitched across entries, and not
            # matched on the first six words alone.
            if not any(f" {full} " in f" {entry_text} " for entry_text in by_speaker[attributed]):
                out.append(Violation("quote", f"{probe} (attributed to {attributed})"))
            continue
        if not any(f" {full} " in f" {entry_text} " for entry_text in entry_texts):
            q_unclear = attributed is None or attributed in _NON_NAME
            out.append(Violation("quote", probe, unclear=q_unclear,
                                 reason="unattributed" if q_unclear else ""))

    return out
