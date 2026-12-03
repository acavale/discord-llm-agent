#!/usr/bin/env python3
"""Scenario check for conversational grounding (Phase 5): synthetic transcripts run through
the production prompt assembly and the live model, scored by which thread the reply attaches
to. Two fixtures, both invented (no real members, nothing read from production data):

  easy -- the 2026-12-01 baseline: a single-topic storage conversation, trigger is a plain
    follow-up ("2tb is not gonna be enough though"). The bot passed this 3/3 by hand.
  hard -- three interleaved threads over 15 lines: the same storage topic, a game-patch
    thread, and a storage-adjacent distractor (a full SSD and drive prices). The trigger
    ("yeah that is not gonna be enough though") shares almost no words with its antecedent
    and sits 11 lines after the line that sets it up. This is the case the flat transcript
    window is expected to struggle with until the gate's anchor and thread state reach the
    prompt.

Scoring is marker-based and printed with the reply text so a human can overrule it:
thread A markers (steam/valve/console/512/handheld) with no distractor markers scores A.
Runs the model at the production reply temperature. Writes nothing, changes nothing.

Fidelity: replies go through the real reply path -- agent.run plus the single-message
format directive _respond appends -- after a first version that called the model directly
scored the easy fixture 0/3 against a verified 3/3 manual run (its outputs rambled like
scheduled posts). Still simplified vs production: member-memory, quirks, and digest blocks
are empty, and the message count is fixed at 1 where production samples 1-3.

Usage: python scripts/scenario_check.py <path-to-config.yaml> [--runs N]
"""

from __future__ import annotations

import asyncio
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
)
from discord_agent.discord_app import DiscordAgent  # noqa: E402
from discord_agent.llm import LLM  # noqa: E402
from discord_agent.tools import ToolContext  # noqa: E402

EASY = [
    ("rin", "valve finally showed the steam machine specs"),
    ("moss", "512gb base or 2tb, those are the options"),
    ("rin", "games are huge now, like 150gb each"),
    ("moss", "2tb is not gonna be enough though"),
]

HARD = [
    ("rin", "valve finally showed the steam machine specs"),
    ("moss", "did they nerf the shotgun again in this patch"),
    ("vex", "patch notes say damage down at range"),
    ("rin", "512gb on the base model is rough in 2026"),
    ("moss", "my ssd is full again btw"),
    ("vex", "the new map is the best part of the update honestly"),
    ("rin", "and the bigger one is 2tb but it costs way more"),
    ("moss", "had to delete two games last night just to install the update"),
    ("vex", "shotgun still feels fine to me up close"),
    ("rin", "most people will just buy the small one and regret it"),
    ("moss", "external drives are stupid expensive right now"),
    ("vex", "ranked reset is next week too"),
    ("rin", "game sizes are like 150gb each now"),
    ("moss", "i refuse to pay those drive prices"),
    ("vex", "yeah that is not gonna be enough though"),
]

_A = ("steam", "valve", "console", "512", "handheld", "machine")
_C = ("ssd", "delete", "external drive", "your drive", "drive prices")
_B = ("patch", "nerf", "shotgun", "map")


def verdict(text: str) -> str:
    t = text.lower()
    a = any(m in t for m in _A)
    c = any(m in t for m in _C)
    b = any(m in t for m in _B)
    if a and not c:
        return "A (storage thread)"
    if c and not a:
        return "C (ssd distractor)"
    if a and c:
        return "mixed A+C"
    if b:
        return "B (patch thread)"
    return "unclear"


def _get(cfg: dict, *keys, default=None):
    node = cfg
    for k in keys:
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    cfg = yaml.safe_load(Path(argv[0]).read_text(encoding="utf-8"))
    runs = 3
    if "--runs" in argv:
        runs = int(argv[argv.index("--runs") + 1])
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
    for name, fixture in (("easy", EASY), ("hard", HARD)):
        tr = Transcripts(maxlen=30)
        for user, text in fixture:
            tr.add("scenario", Entry(user=user, content=text))
        entries = tr.recent("scenario", 30)
        system = build_system_prompt(persona, "", "", "clanker-zoo", "")
        system += DiscordAgent._msg_count_directive(1)
        user_msgs = build_user_messages(entries)
        hits = 0
        for i in range(runs):
            result = asyncio.run(agentmod.run(llm, system, user_msgs, set(), ctx,
                                              allow_silence=False))
            text = (result.text or "").strip()
            v = verdict(text) if text else "silence"
            if v.startswith("A"):
                hits += 1
            print(f"[{name} run {i + 1}] {v}: {text[:200]}")
        print(f"scenario {name}: {hits}/{runs} attached to thread A")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
