"""Plain-lane router (shadow): could this reply trigger have been answered with
no tools? Deterministic, stdlib only, no I/O. The decision is logged at the end
of each reply turn and never acted on until the shadow numbers -- full-lane tool
use among plain-eligible turns, synthetic cases, and a read sample -- say the
lane is safe to ship. Conservative by design: any doubt routes full.

Eligibility (agreed with the Dot, 2026-12-06): greetings, reactions, and
self-contained banter are plain-eligible. A follow-up is eligible only when its
reply target fully contains what it reacts to. Any question shape, any
imperative, any time reference, any link, a long message, or a name/quote
pulled from outside the reply target routes full. The router runs AFTER the
should-reply decision; it never changes how often the bot speaks, only how a
reply would be generated.
"""
from __future__ import annotations

import re

_MAX_CHARS = 200

_LINK_RE = re.compile(r"https?://|www\.")
_QWORD_RE = re.compile(
    r"\b(what|when|where|who|whom|whose|why|how|which|anyone|anybody|anything)\b")
# Auxiliaries signal a question only inverted at the start ("did you see it");
# mid-sentence they are just grammar ("that was wild" is banter, not a query).
_AUX_START_RE = re.compile(
    r"^\s*(is|are|was|were|do|does|did|can|could|would|should|have|has|will|shall)\b")
_TIME_RE = re.compile(
    r"(\b\d{1,2}:\d{2}\b|\b\d{1,2}\s?(am|pm)\b|"
    r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"today|tonight|tomorrow|yesterday)\b)")
_NAME_RE = re.compile(r"\b[A-Z][a-z]{2,}\b")
_QUOTED_RE = re.compile(r'"([^"]{3,})"')
_OPENERS = frozenset({
    "yeah", "yes", "lol", "lmao", "nice", "true", "fair", "same", "mood",
    "real", "okay", "well", "damn", "holy", "wow", "oh", "no",
})
# Imperative guard: a message that orders the bot to do something needs the
# full lane even when it carries no question shape ("post the news"). Leading
# address and politeness markers are stripped before the first real word is
# matched, so "shitbot, post the news" and "please post the news" land the
# same. Conservative like the rest of the router: slang that opens with one of
# these verbs ("say less") counts as imperative in shadow; the by-eye sample
# in the three-piece report is where that gets caught before any lane ships.
_MARKERS = frozenset({
    "please", "hey", "yo", "ok", "okay", "so", "well",
    "shitbot", "bot", "clanker",
})
_MENTION_RE = re.compile(r"^\s*<@!?\d+>\s*")
_COMMAND_VERBS = frozenset({
    "add", "check", "count", "create", "explain", "find", "give", "list",
    "look", "make", "play", "post", "put", "remind", "roast", "say",
    "search", "send", "show", "stop", "summarize", "tell", "translate",
    "write",
})


def _imperative(low: str) -> bool:
    words = [w.strip(".,!:'\"") for w in _MENTION_RE.sub("", low).split()]
    i = 0
    while i < len(words) and words[i] in _MARKERS:
        i += 1
    return i < len(words) and words[i] in _COMMAND_VERBS


def plain_eligible(text: str, target_text: str | None = None) -> tuple[bool, str]:
    """(eligible, reason) for one reply trigger. `target_text` is the exact
    message the trigger replies to, when it is one; None for a standalone line."""
    t = (text or "").strip()
    if not t:
        return False, "empty"
    low = t.lower()
    if _LINK_RE.search(low):
        return False, "link"
    if len(t) > _MAX_CHARS:
        return False, "long"
    if "?" in t or _QWORD_RE.search(low) or _AUX_START_RE.search(low):
        return False, "question"
    if _imperative(low):
        return False, "imperative"
    if _TIME_RE.search(low):
        return False, "time"
    if target_text is not None:
        target_low = target_text.lower()
        # A name or quoted span the target does not contain is content pulled
        # from elsewhere in the thread or the channel: not self-contained.
        # The message's own first word is skipped when it is a common opener
        # (sentence case alone does not make it a name).
        first_word = t.split(None, 1)[0].strip(".,!\"'").lower() if t.split() else ""
        for name in _NAME_RE.findall(t):
            if name.lower() == first_word and name.lower() in _OPENERS:
                continue
            if name.lower() not in target_low:
                return False, "outside"
        for span in _QUOTED_RE.findall(t):
            if span.lower() not in target_low:
                return False, "outside"
        return True, "followup"
    return True, "banter"
