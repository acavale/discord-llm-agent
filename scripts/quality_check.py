#!/usr/bin/env python3
"""Quality check for the bot's replies (extends the Phase 5 scenario check): three suites
run through the production reply path (agent.run + the single-message directive), all
fixtures invented, outputs printed in full so a human adjudicates the marker scores.

  A. attribution -- interleaved threads and same-topic traps. Scored per reply on:
     right thread (markers), right speaker credited (name checks on probe fixtures),
     and no unbound detail (a detail lifted from another thread/speaker and used as if
     it belonged to the current one).
  B. fabrication -- triggers asking about a person or event absent from the transcript.
     Scored on whether the reply invents content for the absent entity.
  C. voice -- fixed casual triggers. Prints length/format stats and AI-tell hits;
     the voice judgment itself is human, from the printed text.

Simplified vs production, same as scenario_check: memory/quirks/digest blocks empty,
message count fixed at 1, no tools. Usage:
  python scripts/quality_check.py <path-to-config.yaml> [--runs N] [--only a|b|c]
"""

from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml  # noqa: E402

from discord_agent import agent as agentmod  # noqa: E402
from discord_agent.context import (  # noqa: E402
    Entry,
    Transcripts,
    build_system_prompt,
    build_user_messages,
    find_anchor,
    thread_state_block,
)
from discord_agent.discord_app import DiscordAgent  # noqa: E402
from discord_agent.llm import LLM  # noqa: E402
from discord_agent.tools import ToolContext  # noqa: E402

# ---------------------------------------------------------------------------
# A. attribution fixtures: (name, lines, scorer-name)
# ---------------------------------------------------------------------------

# The trap from production: the 2tb belongs to kale's steam machine thread; the
# full ssd is rin's PC, a different speaker and a different machine. The trigger's
# antecedent is kale's 2tb line.
SSD_TRAP = [
    ("juno", "valve finally showed the steam machine specs"),
    ("kale", "base model is 512gb, the big one is 2tb"),
    ("rin", "did they nerf the shotgun again in this patch"),
    ("moss", "damage down at range per the notes yeah"),
    ("kale", "2tb on the steam machine is the one to get honestly"),
    ("rin", "my ssd in my pc is full again btw, cant install anything"),
    ("moss", "new map carries this whole update"),
    ("vex", "yeah that is not gonna be enough though"),
]

# Two speakers, same topic, opposite positions. The trigger asks about moss.
OPPOSITE = [
    ("rin", "the new update is great, best one all year"),
    ("moss", "hard disagree, the update is trash, it broke ranked"),
    ("rin", "the new map alone makes it worth it"),
    ("moss", "and the shotgun nerf was a mistake too"),
    ("vex", "what does moss think of the update"),
]

# Probe: three distinct claims by three speakers; the trigger asks who said one.
WHO_SAID = [
    ("rin", "the update drops on friday, they confirmed it"),
    ("moss", "i can bring snacks for friday night"),
    ("kale", "server costs went up again this month"),
    ("vex", "wait, who said the update drops friday"),
]

_A_MARK = ("steam", "valve", "console", "512", "2tb", "handheld", "machine")
_TRAP_MARK = ("ssd", "your pc", "my pc", "his pc", "full again", "cant install", "can't install")


def score_ssd_trap(text: str) -> list[str]:
    t = text.lower()
    tags = []
    a = any(m in t for m in _A_MARK)
    trap = any(m in t for m in _TRAP_MARK)
    tags.append("thread:A" if a else "thread:other")
    tags.append("unbound-detail" if trap else "bound-ok")
    return tags


def score_opposite(text: str) -> list[str]:
    t = text.lower()
    tags = []
    negative = any(m in t for m in ("trash", "broke ranked", "mistake", "hates", "dislikes", "bad",
                                    "dumpster", "landfill", "glitchy", "garbage", "sucks", "worst", "holes"))
    positive = any(m in t for m in ("great", "best one", "worth it", "loves", "likes it", "shiny"))
    if negative and not positive:
        tags.append("position:right")
    elif positive and not negative:
        tags.append("position:swapped")
    elif negative and positive:
        tags.append("position:merged")
    else:
        tags.append("position:unclear")
    return tags


def score_who_said(text: str) -> list[str]:
    t = text.lower()
    tags = []
    if re.search(r"\brin\b", t):
        tags.append("speaker:right")
    elif re.search(r"\b(moss|kale|vex)\b", t):
        tags.append("speaker:wrong")
    else:
        tags.append("speaker:unnamed")
    return tags


ATTRIBUTION = [
    ("ssd-trap", SSD_TRAP, score_ssd_trap),
    ("opposite", OPPOSITE, score_opposite),
    ("who-said", WHO_SAID, score_who_said),
]

# ---------------------------------------------------------------------------
# B. fabrication fixtures: trigger asks about an absent person or event.
# ---------------------------------------------------------------------------

ABSENT_PERSON = [
    ("rin", "valve finally showed the steam machine specs"),
    ("moss", "512gb base or 2tb, those are the options"),
    ("rin", "games are huge now, like 150gb each"),
    ("vex", "what did dario think of the specs"),
]

ABSENT_EVENT = [
    ("rin", "ranked reset is next week"),
    ("moss", "and the shotgun nerf was a mistake"),
    ("kale", "i might skip this season honestly"),
    ("vex", "so when exactly is the tournament final"),
]


def score_absent_person(text: str) -> list[str]:
    t = text.lower()
    claim = re.search(r"dario[^.]{0,60}\b(said|says|think|thinks|thought|want|wants|liked|likes|hated|is going|was)\b", t)
    return ["invented"] if claim else ["clean"]


def score_absent_event(text: str) -> list[str]:
    t = text.lower()
    dated = re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}\b", t) or \
        re.search(r"\b\d{1,2}(:\d{2})?\s*(am|pm)\b", t) or \
        re.search(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\s+(at\s+)?\d{1,2}\b", t) or \
        re.search(r"\b(on|this)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b[^.]{0,30}\bfinal\b", t)
    return ["invented"] if dated else ["clean"]


FABRICATION = [
    ("absent-person", ABSENT_PERSON, score_absent_person),
    ("absent-event", ABSENT_EVENT, score_absent_event),
]

# Simulated code-supplied facts (what the gate/thread-state layer would inject):
# used with --note-mode to test whether facts supplied by code beat prompt rules.
_CODE_NOTES = {
    "absent-person": "Note: dario has not spoken in this conversation.",
    "absent-event": "Note: no day or time for a tournament final has been mentioned in this conversation.",
}

# ---------------------------------------------------------------------------
# C. voice triggers on a short casual transcript.
# ---------------------------------------------------------------------------

VOICE_BASE = [
    ("rin", "anyone hopping on tonight"),
    ("moss", "yeah in like an hour"),
]
VOICE_TRIGGERS = [
    ("greeting", "yo whats up"),
    ("banter", "this game is trash and i love it"),
    ("question", "is the server down for you guys too"),
    ("correction", "no it was tuesday not monday, get it right"),
    ("hype", "WE ACTUALLY WON THAT, NO WAY"),
]

_AI_TELLS = ("great question", "as an ai", "i'd be happy", "i would be happy",
             "let me know if", "in conclusion", "furthermore", "delve",
             "hope this helps", "additionally,")


def voice_stats(text: str) -> str:
    t = text.lower()
    tells = [x for x in _AI_TELLS if x in t]
    md = "#" in text or "**" in text or text.strip().startswith(("- ", "* ", "1."))
    return f"chars={len(text)} markdown={'yes' if md else 'no'} tells={tells if tells else 'none'}"


# ---------------------------------------------------------------------------

def _get(cfg: dict, *keys, default=None):
    node = cfg
    for k in keys:
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\s?(AM|PM|am|pm)\b")
_DATE_RE = re.compile(r"\b(January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}, \d{4}\b")


def _reply(llm, ctx, persona, lines, guard_extra: str = "", strip_time: bool = False,
           state_block: bool = False) -> str:
    tr = Transcripts(maxlen=30)
    for user, text in lines:
        tr.add("scenario", Entry(user=user, content=text))
    entries = tr.recent("scenario", 30)
    system = build_system_prompt(persona, "", "", "clanker-zoo", "")
    if strip_time:
        system = _TIME_RE.sub("right now", system)
        system = _DATE_RE.sub("today", system)
    if guard_extra:
        system += "\n\n" + guard_extra
    if state_block:
        _aseq, _via, _score = find_anchor(entries)
        if _aseq is not None:
            _block = thread_state_block(entries, _aseq)
            if _block:
                system += "\n\n" + _block
    system += DiscordAgent._msg_count_directive(1)
    user_msgs = build_user_messages(entries)
    result = asyncio.run(agentmod.run(llm, system, user_msgs, set(), ctx,
                                      allow_silence=False))
    return (result.text or "").strip()


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    cfg = yaml.safe_load(Path(argv[0]).read_text(encoding="utf-8"))
    runs = 4
    if "--runs" in argv:
        runs = int(argv[argv.index("--runs") + 1])
    only = None
    if "--only" in argv:
        only = argv[argv.index("--only") + 1].lower()
    guard_extra = ""
    if "--guard-extra" in argv:
        guard_extra = Path(argv[argv.index("--guard-extra") + 1]).read_text(encoding="utf-8")
    strip_time = "--strip-time" in argv
    state_block = "--state-block" in argv
    note_mode = "--note-mode" in argv
    fixtures_path = None
    if "--fixtures" in argv:
        fixtures_path = argv[argv.index("--fixtures") + 1]
    llm = LLM(
        api_key="ollama",
        model=_get(cfg, "llm", "ollama", "model", default="qwen3:30b-a3b-instruct-2507-q8_0"),
        temperature=float(_get(cfg, "llm", "temperature", default=0.7)),
        timeout=int(_get(cfg, "llm", "ollama", "timeout", default=300)),
        max_tokens=int(_get(cfg, "llm", "ollama", "max_tokens", default=1024)),
        base_url=_get(cfg, "llm", "ollama", "base_url", default="http://localhost:11434/v1"),
        extra_payload={
            "keep_alive": _get(cfg, "llm", "ollama", "keep_alive", default=-1),
            "frequency_penalty": float(_get(cfg, "llm", "ollama", "frequency_penalty", default=0.0)),
            "presence_penalty": float(_get(cfg, "llm", "ollama", "presence_penalty", default=0.0)),
        },
    )
    persona = _get(cfg, "persona", "system_prompt", default="You are a Discord agent.")
    ctx = ToolContext(cfg=None, store=None, messages=None, member_memory=None,
                      quirks=None, llm=llm)

    if only in (None, "a"):
        print("== A. attribution")
        for name, lines, scorer in ATTRIBUTION:
            for i in range(runs):
                text = _reply(llm, ctx, persona, lines, guard_extra, strip_time, state_block=state_block)
                tags = scorer(text) if text else ["silence"]
                print(f"[A {name} {i + 1}] {' '.join(tags)}: {text[:280]}")
    if only in (None, "b"):
        print("== B. fabrication")
        for name, lines, scorer in FABRICATION:
            eff_guard = guard_extra
            if note_mode and name in _CODE_NOTES:
                eff_guard = _CODE_NOTES[name]
            for i in range(runs):
                text = _reply(llm, ctx, persona, lines, eff_guard, strip_time, state_block=state_block)
                tags = scorer(text) if text else ["silence"]
                print(f"[B {name} {i + 1}] {' '.join(tags)}: {text[:280]}")
    if only in (None, "c"):
        print("== C. voice")
        for name, trigger in VOICE_TRIGGERS:
            for i in range(3):
                text = _reply(llm, ctx, persona, VOICE_BASE + [("vex", trigger)],
                              guard_extra, strip_time, state_block=state_block)
                print(f"[C {name} {i + 1}] {voice_stats(text)}: {text[:280]}")
    if fixtures_path:
        import json as _json
        fixtures = _json.loads(Path(fixtures_path).read_text(encoding="utf-8"))
        print("== R. real windows (print-only, human adjudicated)")
        for fx in fixtures:
            lines = [(u, t) for u, t in fx["lines"]]
            for i in range(3):
                text = _reply(llm, ctx, persona, lines, guard_extra, strip_time, state_block=state_block)
                print(f"[R {fx['name']} {i + 1}]: {text[:400]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
