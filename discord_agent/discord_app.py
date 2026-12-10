"""Discord client: the glue. Routes messages to the one agent, runs the gate for ambient chime-in, feeds
presence to the scheduler, captions images, and handles the owner !inject command. Sending splits to the
2000-char limit. All response paths go through one _run_for_channel helper.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import random
import re
import subprocess
import sys
import time
import uuid
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import discord

from . import agent as agentmod
from . import reflection as reflectmod
from . import reply_timing as rt
from . import tools as toolreg
from .context import (
    Entry,
    Transcripts,
    best_embedding_match,
    build_system_prompt,
    build_user_messages,
    embedding_verdict,
    find_anchor,
    thread_state,
    thread_state_block,
)
from .gate import Gate, RhythmBudget
from .llm import LLM
from .memory import MemberMemory, Quirks
from .messages import Messages
from .router import plain_eligible
from .scheduler import Scheduler
from .supersede import delta_since, wired_decision
from .tools import ToolContext
from .validate import (
    VALIDATOR_REVISION,
    find_violations,
    unclear_reason,
    validation_note,
)

logger = logging.getLogger(__name__)

# Message separator for multi-message replies: a run of 3+ dashes (hyphen/en/em) standing alone, either on
# its own line or surrounded by whitespace inline. Lookarounds keep hyphenated words (e.g. "well-defined")
# and inline scores ("3---2") from splitting.
_MSG_SEP_RE = re.compile(r"(?<=\s)[-\u2013\u2014]{3,}(?=\s)|^[-\u2013\u2014]{3,}(?=\s|$)|(?<=\s)[-\u2013\u2014]{3,}$", re.MULTILINE)

_CONTROL_TOKEN_RE = re.compile(r"<\|.*?\|>")

# Rotating formats for the daily news digest, picked least-recently-used so the digest does not
# arrive in the same shape every day. Each directive is appended to the digest's instruction.
_NEWS_FORMATS = [
    ("newspaper",
     "Format for today: a clean newspaper-style digest, short paragraphs, most important "
     "story first."),
    ("bullets",
     "Format for today: a rapid briefing. Each story gets one bold one-line headline and at "
     "most two sentences under it."),
    ("deep_dive",
     "Format for today: lead with the single biggest story and cover it in depth (background, "
     "why it matters, what happens next), then one line each for the other stories."),
    ("by_theme",
     "Format for today: group the stories by theme (politics, money, world, everything else) "
     "with a short header line per group."),
]

# Rotating formats for the ambient_format schedule, picked least-recently-used the same way, so
# the server's daily ambient post is not the same kind of post every day.
_AMBIENT_FORMATS = [
    ("question_of_the_day",
     "Today's ambient post is a question of the day: one genuinely fun or debatable question "
     "anyone can answer in a line or two. Ask it like you actually want to know, not like a "
     "survey."),
    ("gaming_history",
     "Today's ambient post is this day in gaming history: find something notable that "
     "happened on this date (a release, a launch, a record, a shutdown) and post it as a "
     "short, interesting bit. You must actually run a web search for this -- do not post a "
     "date or event you did not find in the search results. If nothing solid turns up for "
     "today, use the nearest date you can verify and say which date it was."),
    ("hot_take",
     "Today's ambient post is a hot take about gaming or tech: one take, stated like you "
     "believe it, in a couple of sentences. Pick something people will want to argue with. "
     "Do not hedge it."),
    ("would_you_rather",
     "Today's ambient post is a would-you-rather: two options, both tempting or both cursed, "
     "gaming-flavored where it fits. A few lines at most, and make the choice genuinely hard."),
]

# Sampling by intent: scheduled posts are the bot's creative output and run livelier than the
# instance default (0.7); the extraction captures (riddle answer, news topics) run steadier so
# the recorded ground truth is deterministic. Conversational replies keep the default.
_SCHEDULED_TEMPERATURE = 0.9
_CAPTURE_TEMPERATURE = 0.2
# Nobody waits on a scheduled post, so its generations get far more time than a conversational
# reply: the 300s client default ate the 2026-11-30 news digest on its third call (two search
# rounds in, then a read timeout and silence). Scheduled runs only; replies keep the default.
_SCHEDULED_TIMEOUT = 900
# A scheduled run gets this much wall clock in total before it is abandoned with a loud log
# line. Generous on purpose (a slow multi-round run is legitimate); the point is that a run
# parked on a dead connection can no longer sit silent forever.
_SCHEDULED_RUN_BUDGET = 2400


async def _run_with_budget(coro, budget: float, label: str):
    """Await coro under a hard wall-clock budget. On timeout, log loudly and return None
    instead of raising, so a stuck run ends as a visible failure, not a silent park.

    The run task is shielded on purpose: a plain wait_for cancels the task and then waits
    for the cancellation to land, and a run parked inside a layer that swallows
    CancelledError never lands it -- on 2026-12-02 a run sat 100 minutes past its budget
    with not even the timeout error printed. Shielding lets the timeout fire regardless;
    the parked frame is logged so the next hang names itself, and the corpse is cancelled
    and left rather than awaited."""
    task = asyncio.ensure_future(coro)
    try:
        return await asyncio.wait_for(asyncio.shield(task), timeout=budget)
    except (asyncio.TimeoutError, TimeoutError):
        parked = "stack unavailable"
        try:
            frames = task.get_stack(limit=8)
            if frames:
                last = frames[-1]
                parked = (f"{last.f_code.co_filename.rsplit('/', 1)[-1]}:"
                          f"{last.f_lineno} in {last.f_code.co_name}")
        except Exception:  # noqa: BLE001 -- the log line matters, not this probe
            pass
        logger.error("schedule %s exceeded its %ss run budget; abandoning the run (parked: %s)",
                     label, int(budget), parked)
        task.cancel()
        return None

# Directive appended to the poll_time schedule's instruction: the post is a native Discord
# poll via the create_poll tool, not a text question.
_POLL_DIRECTIVE = (
    "For this post, run a server poll: pick a fun this-or-that question the server would "
    "actually vote on (gaming, food, tech, petty debates), then call the create_poll tool "
    "with the question, 2-4 short options, and a 24-hour duration. After the poll is posted, "
    "keep your message to one short line pointing at it. Do not write the question and "
    "options out as plain text -- the poll itself carries them."
)

# Words too common to be worth banning as part of a phrase (a rut is "the vibe", not "of the").
_PHRASE_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "you", "your", "i", "im", "its", "it", "is", "was", "to", "of",
    "in", "on", "at", "for", "with", "that", "this", "just", "like", "so", "my", "me", "we", "they",
    "he", "she", "be", "are", "got", "get", "do", "not", "no", "if", "as", "about", "out", "up",
}

# A question aimed at the bot usually ends in '?' but the crew rarely punctuates, so also catch
# question-leading verbs/pronouns at the start of the line.
_QUESTION_LEAD_RE = re.compile(
    r"^(are|is|was|were|do|did|does|can|could|will|would|should|have|has|had|am|whats|what|who|when|"
    r"where|why|how|which|you)\b", re.IGNORECASE)


def recent_phrase_bans(bot_messages: list[str], limit: int = 14) -> list[str]:
    """2-3 word phrases that appear in 2+ of the given (recent) bot messages -- i.e. a rut forming.

    Module-level so the behavior-check script can build the exact same list the bot uses.
    """
    counts: dict[str, int] = {}
    for m in bot_messages:
        words = re.sub(r"[^a-z0-9 ]+", " ", (m or "").lower()).split()
        seen: set[str] = set()
        for n in (2, 3):
            for i in range(max(0, len(words) - n + 1)):
                chunk = words[i:i + n]
                if all(w in _PHRASE_STOPWORDS for w in chunk):
                    continue
                phrase = " ".join(chunk)
                if len(phrase) >= 7:
                    seen.add(phrase)
        for phrase in seen:
            counts[phrase] = counts.get(phrase, 0) + 1
    ranked = sorted((p for p, c in counts.items() if c >= 2), key=lambda p: (-counts[p], p))
    return ranked[:limit]


def greeting_skeleton(text: str, drop_tokens: set[str] | None = None) -> str:
    """A greeting's shape with the specifics stripped: normalized words minus the greeted person's
    name tokens, first 8. Two greetings sharing a skeleton are the same greeting in a different
    name, whatever the wording after the opening does."""
    words = re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower()).split()
    if drop_tokens:
        words = [w for w in words if w not in drop_tokens]
    return " ".join(words[:8])


def phrase_cooldown_block(bans: list[str]) -> str:
    if not bans:
        return ""
    return (
        "\n\nPHRASES ON COOLDOWN -- you have already used these recently (or they are permanently "
        "off-limits). Do NOT use any of them, in any form, in this message; say the thing a "
        "completely different way: " + ", ".join(f'"{b}"' for b in bans[:18])
    )


def question_directive_block(text: str) -> str:
    """Directive naming an actual question asked of the bot, or "" if the text isn't one."""
    text = (text or "").strip()
    if not text or len(text) > 400:
        return ""
    if "?" not in text and not _QUESTION_LEAD_RE.match(text):
        return ""
    return (
        f"\n\nTHE NEWEST MESSAGE IS A DIRECT QUESTION TO YOU: \"{text[:200]}\"\n"
        "Your FIRST sentence must actually answer it -- a real yes/no/the actual fact, in plain words. "
        "Only after answering may you joke or add anything. A joke instead of an answer, or a reply "
        "that leaves the question unaddressed, is a failed message."
    )


def _strip_control_tokens(text: str) -> str:
    """Drop model control/special tokens like <|eos|> that occasionally leak into generated content."""
    return _CONTROL_TOKEN_RE.sub("", text or "").strip()


# Appended to the system prompt on every turn AFTER the first in a send-chain, so a follow-up message
# continues the thought instead of repeating the line(s) the bot just sent.
_FOLLOWUP_TURN_HINT = (
    "\n\nThis is a FOLLOW-UP message in the same burst: you already sent your latest line(s), shown above as "
    "your most recent messages. Say only the next thing that genuinely adds something, keep it short, and do "
    "NOT repeat or rephrase what you just said. If someone replied in the meantime, react to that."
)

# Appended to every presence-greeting directive. The greeting RATE is set by the scheduler and is not
# touched here; this only varies the wording, because the greetings had collapsed onto one simile
# template reused on everyone.
_GREETING_VARIETY = (
    " Vary the SHAPE of the greeting itself: never open two greetings the same way, and never reuse a "
    "simile, metaphor, or sentence skeleton you have used on anyone else. Pick a different form each "
    "time -- a question, a callback to something they said or did, a short one-liner, a plain hello."
)


class DiscordAgent(discord.Client):
    def __init__(self, cfg, store, **kwargs) -> None:
        # Generated text must never ping @everyone/@here, roles, or arbitrary users. Replies still notify
        # the person being replied to.
        kwargs.setdefault("allowed_mentions", discord.AllowedMentions(
            everyone=False, roles=False, users=False, replied_user=True))
        super().__init__(**kwargs)
        self.cfg = cfg
        self.store = store
        # Startup identity for the transfer-state snapshot: one id per process,
        # the checkout build resolved once here, emitted once at readiness so
        # the snapshot can bind a deploy stamp to this exact startup instead of
        # trusting a bare login line (which names a Discord identity, not a build).
        self._startup_id = uuid.uuid4().hex[:12]
        self._startup_build = self._resolve_build()
        self._startup_created = self._resolve_created()
        self._startup_emitted = False
        self.prefix = cfg.get("bot", "command_prefix", default="!")
        self.creator_id = str(cfg.get("bot", "creator_user_id", default=""))
        self.guild_id = str(cfg.get("bot", "guild_id", default=""))
        self.persona_template = cfg.get("persona", "system_prompt", default="You are a Discord agent.")
        self.max_rounds = int(cfg.get("llm", "max_tool_rounds", default=6))
        self.max_len = int(cfg.get("context", "max_response_length", default=2000))
        self.transcript_n = int(cfg.get("context", "transcript_messages", default=30))
        self.style_samples = int(cfg.get("context", "style_samples", default=0))
        # Phrases permanently off-limits (model-invented catchphrases it anchors on). Editable in config.
        self.banned_phrases = [str(p).lower().strip() for p in
                               (cfg.get("context", "banned_phrases", default=None) or []) if str(p).strip()]
        # Skeletons of the greetings this bot has actually sent lately, persisted across restarts.
        # The variety instruction in the prompt did not stop the greetings collapsing onto one
        # opening frame, so _on_schedule enforces against this list the way _violates_ban enforces
        # the permanent bans: regenerate once, then drop the post.
        self._greet_skeleton_path = self.store.root / "greet_skeletons.json"
        self._greet_skeletons: list[str] = self._load_greet_skeletons()
        # Same skeleton guard for the other scheduled posts, keyed by schedule id: the greeting
        # guard proved the mechanism, and the time-based posts (news, riddles, bits) had no
        # structural variety check at all, only the prompt. Separate file so the greeting
        # measurement series stays untouched.
        self._post_skeleton_path = self.store.root / "post_skeletons.json"
        self._post_skeletons: dict[str, list[str]] = self._load_post_skeletons(self._post_skeleton_path)
        # The most recent riddle post and the answer captured when it was posted, so the
        # next-day reveal schedule answers the riddle that was actually asked instead of
        # reconstructing (or inventing) one from chat context.
        self._riddle_state_path = self.store.root / "riddle_state.json"
        self._riddle_state: dict | None = self._load_riddle_state(self._riddle_state_path)
        # Topics of the most recent news digests, captured when each digest was posted, so the
        # next digest can be steered away from re-leading with the same stories.
        self._news_topics_path = self.store.root / "news_topics.json"
        self._news_topics: list[str] = self._load_news_topics(self._news_topics_path)
        # Which digest formats ran recently, so the next one picks the least-recently-used.
        self._news_format_path = self.store.root / "news_format.json"
        self._news_format_history: list[str] = self._load_news_format_history(self._news_format_path)
        self._pending_news_format: str | None = None
        # Same rotation for the ambient_format schedule's post kinds.
        self._ambient_format_path = self.store.root / "ambient_format.json"
        self._ambient_format_history: list[str] = self._load_id_history(
            self._ambient_format_path, {fid for fid, _ in _AMBIENT_FORMATS})
        self._pending_ambient_format: str | None = None
        _w = cfg.get("context", "message_count_weights", default=None) or [0.5, 0.35, 0.15]
        _w = [float(x) for x in _w][:3]
        while len(_w) < 3:
            _w.append(0.0)
        self.msg_count_weights = _w if sum(_w) > 0 else [0.5, 0.35, 0.15]  # weights for 1/2/3-message replies
        self.chain_enabled = bool(cfg.get("context", "send_chain", default=False))  # step 3 switches paths to it
        self.state_block_enabled = bool(cfg.get("grounding", "state_block", default=False))
        self.validation_enforced = bool(cfg.get("grounding", "enforce_validation", default=False))
        self.supersession_enforced = bool(cfg.get("grounding", "supersession_enforce", default=False))
        self.chain_max = max(int(cfg.get("context", "send_chain_max", default=3)), 1)  # hard cap per send-chain
        # Post-chain reflection: after a real conversation, sometimes learn durable member facts from it.
        self.reflect_enabled = bool(cfg.get("context", "reflect_after_chat", default=True))
        self.reflect_prob = float(cfg.get("context", "reflect_probability", default=0.35))
        self.reflect_cooldown_s = float(cfg.get("context", "reflect_cooldown_seconds", default=600))
        self._last_reflect: dict[str, float] = {}  # cid -> monotonic ts of last reflection (per-channel throttle)

        self.llm_provider = str(cfg.get("llm", "provider", default="grok")).lower()
        _temp = float(cfg.get("llm", "temperature", default=0.7))
        if self.llm_provider == "ollama":
            self.llm = LLM(
                api_key="ollama",  # local Ollama ignores auth; any non-empty string works
                model=cfg.get("llm", "ollama", "model", default="qwen3:30b-a3b-instruct-2507-q8_0"),
                temperature=_temp,
                timeout=int(cfg.get("llm", "ollama", "timeout", default=120)),
                max_tokens=int(cfg.get("llm", "ollama", "max_tokens", default=3072)),
                base_url=cfg.get("llm", "ollama", "base_url", default="http://localhost:11434/v1"),
                extra_payload={
                    "keep_alive": cfg.get("llm", "ollama", "keep_alive", default=-1),
                    "frequency_penalty": float(cfg.get("llm", "ollama", "frequency_penalty", default=0.0)),
                    "presence_penalty": float(cfg.get("llm", "ollama", "presence_penalty", default=0.0)),
                },
            )
        else:
            self.llm = LLM(
                api_key=cfg.secrets.xai_api_key,
                model=cfg.get("llm", "model", default="grok-4-fast-reasoning"),
                temperature=_temp,
            )
        # Image captioning always uses a vision-capable Grok model, even when the main model is local
        # (the local Instruct model is text-only). Cheap: only fires on images in active channels.
        self.vision_llm = LLM(
            api_key=cfg.secrets.xai_api_key,
            model=cfg.get("llm", "vision_model", default="grok-4-fast-reasoning"),
            temperature=_temp,
        )
        self.msgstore = Messages(store.guild_log(self.guild_id), store.index_db)
        self.member_memory = MemberMemory(store.member_memory_file)
        self.quirks = Quirks(store.quirks_file)
        self.transcripts = Transcripts(maxlen=self.transcript_n)
        self.gate = Gate(floor=float(cfg.get("chime_in", "gate_floor", default=0.5)))
        self.budget = RhythmBudget(
            hourly_budget=int(cfg.get("chime_in", "per_channel_hourly_budget", default=6)),
            post_speak_cooldown_s=float(cfg.get("chime_in", "post_speak_cooldown_seconds", default=30)),
        )
        self.name_aliases = [a.lower() for a in (cfg.get("chime_in", "name_aliases", default=None)
                             or ["agent", "bot"])]
        self.name_drop_prob = float(cfg.get("chime_in", "name_drop_probability", default=0.65))
        self.debounce_secs = float(cfg.get("chime_in", "debounce_seconds", default=2.5))
        self._pending: dict[str, dict] = {}
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._chain_cancel: dict[str, asyncio.Event] = {}  # cid -> set() asks an active send-chain to wrap up
        self.enabled_tools = toolreg.enabled_from_config(cfg)

        self.channels_cfg = cfg.get("channels", default={}) or {}
        self.channel_names = {cid: c.get("name", cid) for cid, c in self.channels_cfg.items()}

        self.scheduler = Scheduler(
            scheduler_file=store.scheduler_file,
            on_intent=self._on_schedule,
            is_channel_busy=lambda cid: self.transcripts.velocity(cid) >= 4,
            tick_seconds=int(cfg.get("scheduler", "tick_seconds", default=30)),
            greet_probability=float(cfg.get("scheduler", "greet_probability", default=1.0)),
        )
        self._scheduler_task: asyncio.Task | None = None

    @staticmethod
    def _resolve_build() -> str:
        try:
            out = subprocess.run(
                ["git", "-C", str(Path(__file__).resolve().parent.parent),
                 "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=5)
            return out.stdout.strip() or "unknown"
        except Exception:  # noqa: BLE001
            return "unknown"

    @staticmethod
    def _resolve_created() -> int | None:
        # This process's OS creation time as a Windows FileTime integer
        # (100ns ticks), read from the same source the snapshot's live probe
        # reads (Get-Process StartTime), so the two compare exactly -- two
        # creations inside one second still differ. The value stays an
        # integer end to end: at this magnitude a float cannot hold it
        # exactly. Windows only; elsewhere the startup record carries no
        # creation evidence and the snapshot keeps still-serving unverified
        # rather than guessing from a time window.
        if sys.platform != "win32":
            return None
        expr = (f"(Get-Process -Id {os.getpid()} -ErrorAction Stop)"
                ".StartTime.ToUniversalTime().ToFileTimeUtc()")
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command", expr],
                                 capture_output=True, text=True, timeout=5)
            return int(out.stdout.strip())
        except Exception:  # noqa: BLE001
            return None

    def _emit_startup_line(self) -> None:
        # Exactly once per process: on_ready can refire on reconnect, and the
        # snapshot binds a deploy to the FIRST readiness of a startup id.
        if self._startup_emitted:
            return
        self._startup_emitted = True
        created = (str(self._startup_created)
                   if self._startup_created is not None else "unknown")
        logger.info("startup: id=%s build=%s pid=%s created=%s",
                    self._startup_id, self._startup_build, os.getpid(), created)

    # ---------- lifecycle ----------
    async def on_ready(self) -> None:
        logger.info("Logged in as %s (%s)", self.user, self.user.id if self.user else "?")
        await asyncio.to_thread(self.msgstore.ingest_archive)
        if self.cfg.get("scheduler", "enabled", default=True) and self._scheduler_task is None:
            self._scheduler_task = asyncio.create_task(self.scheduler.run_forever())
        await self._refresh_presence()
        logger.info("Tools enabled: %s", ", ".join(sorted(self.enabled_tools)))
        logger.info("LLM provider: %s (model %s)", self.llm_provider, self.llm.model)
        if self.llm_provider == "ollama":
            asyncio.create_task(self._warmup_llm())
        else:
            self._emit_startup_line()

    async def _warmup_llm(self) -> None:
        """Fire one tiny completion so Ollama loads the model into memory before the first real message;
        with keep_alive=-1 it then stays resident (no per-message reload). Best-effort."""
        try:
            await asyncio.to_thread(self.llm.complete, [{"role": "user", "content": "hi"}], None)
            logger.info("llm warm-up done: %s resident", self.llm.model)
        except Exception:  # noqa: BLE001
            logger.exception("llm warm-up failed (model will load on first message instead)")
        # Readiness either way: a failed warm-up still leaves a serving bot.
        self._emit_startup_line()

    async def on_presence_update(self, before, after) -> None:
        await self._refresh_presence()

    async def _refresh_presence(self) -> None:
        guild = discord.utils.get(self.guilds, id=int(self.guild_id)) if self.guild_id else None
        if not guild:
            return
        groups = self._identity_groups()
        records = []
        for m in guild.members:
            if m.bot or str(m.status) == "offline":  # exclude bots: monitor humans only
                continue
            forms = {n.lower() for n in (m.name, m.display_name, getattr(m, "global_name", None),
                                         getattr(m, "nick", None)) if n}
            names = set(forms)
            # Alias bridge: if a member matches a known profile by any current name, treat ALL their
            # recorded aliases as present too, so a schedule keyed to an old handle still matches.
            for group in groups:
                if group & forms:
                    names |= group
            platforms = [p for p in ("desktop", "mobile", "web")
                         if str(getattr(m, f"{p}_status", "offline")) != "offline"]
            acts = [a for a in (self._activity_norm(act) for act in (m.activities or [])) if a]
            records.append({
                "key": str(m.id),
                "display": m.display_name,
                "names": names,
                "status": str(m.status),
                "platforms": platforms,
                "activities": acts,
            })
        self._presence_roster = self._presence_roster_text(records)
        await self.scheduler.on_presence(records)

    @staticmethod
    def _activity_norm(act) -> dict | None:
        """Normalize a discord Activity into {type, name}. type is the ActivityType name (playing,
        listening, streaming, watching, custom, competing). Returns None when there's no usable name."""
        try:
            atype = act.type.name.lower() if getattr(act, "type", None) is not None else "unknown"
        except AttributeError:
            atype = "unknown"
        if isinstance(act, discord.Spotify):
            name = f"{act.artist} - {act.title}"
        else:
            name = getattr(act, "name", "") or ""
        name = name.strip()
        return {"type": atype, "name": name} if name else None

    @staticmethod
    def _presence_roster_text(records: list[dict]) -> str:
        """Compact snapshot of who is online and what they are doing, grouped by activity, so a fired
        presence post can coordinate the whole room (squad people up, needle whoever's off alone)."""
        if not records:
            return ""
        by: dict[tuple, set] = {}
        idle: list[str] = []
        for r in records:
            acts = [a for a in (r.get("activities") or [])
                    if a["type"] in ("playing", "streaming", "watching", "competing", "listening")]
            if not acts:
                idle.append(r["display"])
                continue
            for a in acts:
                by.setdefault((a["type"], a["name"]), set()).add(r["display"])
        verb = {"playing": "playing", "listening": "listening to", "streaming": "streaming",
                "watching": "watching", "competing": "competing in"}
        lines = []
        for (atype, name), users in sorted(by.items(), key=lambda kv: (-len(kv[1]), min(kv[1]))):
            lines.append(f"- {verb.get(atype, atype)} {name}: {', '.join(sorted(users))}")
        if idle:
            lines.append(f"- online, nothing showing: {', '.join(sorted(idle))}")
        return "Right now in the server:\n" + "\n".join(lines)

    @staticmethod
    def _presence_event_line(match: dict) -> str:
        """The single line stating exactly what just changed. Used to anchor a presence-fired post on the
        real event (this person, this game/song) instead of a generic room summary."""
        user = match.get("user") or "someone"
        act = (match.get("activity_name") or "").strip()
        atype = (match.get("activity_type") or "").strip()
        if act and atype != "custom":
            verb = {"playing": "playing", "listening": "listening to", "streaming": "streaming",
                    "watching": "watching", "competing": "competing in"}.get(atype, "on")
            return (f"WHAT JUST CHANGED: {user} is now {verb} {act}. THIS is the event that triggered you, so "
                    f"open on it and talk about {user} and {act} specifically." + _GREETING_VARIETY)
        extra = f" (status: {act})" if act else ""
        return (f"WHAT JUST CHANGED: {user} just came online{extra}. THIS is the trigger, so say something "
                f"to {user} specifically -- riff on who they are, what they've been into lately, an inside "
                f"joke, the day/time, or whatever's actually going on. React to THEM, not the room, and MIX "
                f"IT UP: do NOT default to the 'you're online but not in a game, stop lurking, go boot "
                f"something' bit -- you have run that into the ground on everyone." + _GREETING_VARIETY)

    def _identity_groups(self) -> list[set[str]]:
        groups = []
        for u in self.member_memory.data.get("users", []):
            toks = {u.get("name", "").lower()} | {a.lower() for a in u.get("aliases", [])}
            toks.discard("")
            if toks:
                groups.append(toks)
        return groups

    # ---------- messages ----------
    @staticmethod
    def _reply_context(message) -> tuple[str | None, str | None, int | None]:
        """(author, snippet, message id) of the message this one replies to, when resolved."""
        ref = getattr(message, "reference", None)
        resolved = getattr(ref, "resolved", None) if ref else None
        if resolved is None or getattr(resolved, "author", None) is None:
            return None, None, None
        text = (getattr(resolved, "content", "") or "").strip()
        return resolved.author.display_name, (text[:200] or None), getattr(resolved, "id", None)

    async def on_message(self, message: discord.Message) -> None:
        received = time.monotonic()
        if message.author == self.user:
            return
        if message.author.bot:  # ignore all other bots/webhooks: no replies, no archive, no triggers
            return
        is_dm = message.guild is None
        content = message.content or ""

        if content.startswith(self.prefix):
            await self._handle_command(message, is_dm)
            return

        cid = str(message.channel.id)
        clean = self._clean(message)
        # A human just spoke here: if a send-chain is mid-flight, tell it to wrap up so the bot doesn't
        # monologue over them. The normal handling below then responds to this new message.
        self._signal_chain_stop(cid)

        # DMs: answered for the owner and members of the bot's server; anyone outside it is ignored. Tools in
        # a DM still only see the server's public channels. No guild archive either way.
        if is_dm:
            if not await self._dm_allowed(message):
                return
            image_descs = await self._caption_images(message.attachments) if message.attachments else []
            rtu, rtt, rmid = self._reply_context(message)
            self.transcripts.add(cid, Entry(user=message.author.display_name,
                                            content=clean or "[image]", image_descs=image_descs,
                                            reply_to_user=rtu, reply_to_text=rtt,
                                            msg_id=message.id, reply_to_msg_id=rmid))
            self._cancel_pending(cid)
            await self._respond_now(message.channel, cid, allow_silence=False, received=received)
            return

        mentioned = self.user in message.mentions
        replied = bool(
            message.reference and getattr(message.reference, "resolved", None)
            and getattr(message.reference.resolved, "author", None) == self.user
        )
        chime = self.channels_cfg.get(cid, {}).get("chime_in", "off")
        chime_on = chime not in ("off", False, None)
        is_name_drop = self._is_name_drop(clean)

        # Caption images only in the allowlisted channels (where the bot actually responds). Everywhere else is
        # archive-only, so a caption would never be used -- skip the vision call.
        active = chime_on
        image_descs = await self._caption_images(message.attachments) if (active and message.attachments) else []

        # archive + transcript (every channel the bot can see, for recall + global awareness)
        if self.cfg.get("archive", "enabled", default=True):
            await asyncio.to_thread(
                self.msgstore.log, self.guild_id, cid, str(message.author.id),
                message.author.display_name, clean or "[image]", "text", False,
            )
        rtu, rtt, rmid = self._reply_context(message)
        self.transcripts.add(cid, Entry(user=message.author.display_name, content=clean or "[image]",
                                        image_descs=image_descs, reply_to_user=rtu, reply_to_text=rtt,
                                        msg_id=message.id, reply_to_msg_id=rmid))

        # PENNED to the configured allowlisted channels: everywhere else (general/game) the bot ONLY archives
        # + learns from the chatter, and NEVER responds -- not to @mentions, replies, or name-drops.
        if not chime_on:
            # READ-ONLY channels still drive LEARNING: reflect on this conversation so durable per-member
            # facts get recorded from the channels people actually talk in. Same throttle as elsewhere
            # (cooldown + probability + needs real conversation), and it never sends anything here.
            self._maybe_reflect(cid)
            return

        # Hard trigger: mention or reply. Answers immediately (in a allowlisted channel; cancel any pending
        # debounced reply first so we don't double up). The per-channel hourly budget is the only cap: a
        # direct address is answered unless the bucket is spent.
        if mentioned or replied:
            if not self.budget.has_budget(cid):
                logger.info("ch%s direct address skipped: hourly budget spent", cid)
                return
            self._cancel_pending(cid)
            await self._respond_now(message.channel, cid, allow_silence=False, consume_budget=True, received=received)
            return

        # Name-drop (typed name, no @): in a allowlisted channel only (general/game already returned above).
        # Also a direct address, so it is answered every time -- no probability roll; the hourly budget is
        # the only cap. Debounced like the rest. (Riddle answers land here too whenever they name the bot,
        # and as plain messages in a chime-all channel just below; both paths now always fire.)
        if is_name_drop:
            if not self.budget.has_budget(cid):
                logger.info("ch%s name-drop skipped: hourly budget spent", cid)
                return
            self._schedule_response(message.channel, cid, allow_silence=False, consume_budget=True, received=received)
            return

        # Ambient autonomy: only in chime channels.
        if not chime_on:
            return
        if chime == "all":  # respond to every message (forced; the persona decides how)
            self._schedule_response(message.channel, cid, allow_silence=False, consume_budget=False, received=received)
            return
        floor = 0.75 if chime == "limited" else None
        ok, reason = self.gate.should_consider(clean, self.transcripts, cid, floor=floor)
        if not ok or not self.budget.can_speak(cid):
            logger.debug("ch%s ambient skip: %s", cid, reason)
            return
        logger.info("ch%s ambient consider: %s", cid, reason)
        self._schedule_response(message.channel, cid, allow_silence=True, consume_budget=True, received=received)

    # ---------- the shared response path ----------
    async def _respond(self, channel, cid: str, allow_silence: bool, consume_budget: bool = False, *, timing=None) -> None:
        entries = self.transcripts.recent(cid, self.transcript_n)
        # Supersession window (pinned 2026-12-09): the generation-start point is the
        # newest entry in this snapshot; anything human arriving after its seq, while
        # generation runs, is the delta. The ask (last human entry) is recorded
        # separately from the window start even though they usually coincide.
        _start_seq = entries[-1].seq if entries else 0
        _window_start_id = entries[-1].msg_id if entries else None
        _ask_id = next((e.msg_id for e in reversed(entries) if not e.is_bot), None)
        # Receipt time for the user-perceived latency metric: the trigger entry's ts is when
        # the message landed. It stays a local, passed only to this turn's own send (below),
        # so a turn that stays quiet leaves nothing behind for a later send to pick up.
        receipt_ts = entries[-1].ts if entries and not entries[-1].is_bot else None
        _state_block = ""
        try:  # shadow continuation gate: classify only, never affects the prompt yet
            _aseq, _via, _score = find_anchor(entries)
            if entries:
                logger.info("gate: ch%s trigger=#%s anchor=%s via=%s score=%.2f",
                            cid, entries[-1].seq, f"#{_aseq}" if _aseq else "none", _via, _score)
                if _aseq is not None:  # shadow thread state: logged only, not in prompts yet
                    _ts = thread_state(entries, _aseq)
                    logger.info("thread-state: ch%s anchor=#%s participants=%d entities=%s open_q=%s",
                                cid, _aseq, len(_ts["participants"]),
                                ",".join(f"{t}@#{s}" for t, s in _ts["entities"]) or "-",
                                f"#{_ts['open_question']}" if _ts["open_question"] else "none")
                    if self.state_block_enabled:
                        _state_block = thread_state_block(entries, _aseq)
                if _via == "abstain" and len(entries) >= 2 and not entries[-1].is_bot:
                    asyncio.create_task(self._gate_embed_shadow(cid, entries))
        except Exception:
            pass
        if self.chain_enabled:
            system = self._system_for(cid, channel, self._present_users(cid))
            if _state_block:
                system += "\n\n" + _state_block
            user_msgs = build_user_messages(entries)
            await self._emit_chain(channel, cid, system, user_msgs,
                                   allow_silence=allow_silence, consume_budget=consume_budget, timing=timing)
            self._maybe_reflect(cid)
            return
        system = self._system_for(cid, channel, self._present_users(cid))
        if _state_block:
            system += "\n\n" + _state_block
        target = random.choices([1, 2, 3], weights=self.msg_count_weights, k=1)[0]
        system += self._msg_count_directive(target)
        user_msgs = build_user_messages(entries)
        ctx = ToolContext(self.cfg, self.store, self.msgstore, self.member_memory, self.quirks,
                           channel=channel, guild=self._tool_guild(channel), llm=self.llm, vision_llm=self.vision_llm)
        async with channel.typing():
            result = await rt.generate(timing, "initial", agentmod.run(
                self.llm, system, user_msgs, self.enabled_tools, ctx,
                allow_silence=allow_silence, max_rounds=self.max_rounds,
                kind="reply"
            ))
            # The latency bucket is stamped from the union of tools across every attempt in
            # this turn (first try, ban retry, validation regen): a searched first attempt
            # followed by a quiet regen still spent the search time.
            turn_tools = set(result.tools or ())
            # Enforcement pass: if a permanently-banned catchphrase slipped through the prompt-level
            # cooldown, regenerate ONCE with the offender named. Costs one extra call, only when it fires.
            offender = self._violates_ban(result.text or "")
            if offender:
                logger.info("ch%s reply used banned phrase %r; regenerating once", cid, offender)
                retry_system = system + (
                    f"\n\nYour previous attempt used the forbidden phrase \"{offender}\". Write the message "
                    f"again from scratch WITHOUT that phrase or any variation of it, and without the same "
                    f"opening. Do not mention this instruction."
                )
                result = await rt.generate(timing, "ban_retry", agentmod.run(
                    self.llm, retry_system, user_msgs, self.enabled_tools, ctx,
                    allow_silence=allow_silence, max_rounds=self.max_rounds,
                    kind="retry"
                ))
                turn_tools |= set(result.tools or ())
                if self._violates_ban(result.text or ""):
                    rt.suppressed(timing)
                    logger.info("ch%s retry still used a banned phrase; staying quiet", cid)
                    return
        if not result.text:
            return
        if self._too_repetitive(cid, result.text):
            rt.suppressed(timing)
            logger.info("ch%s suppressed a near-duplicate reply (anti-loop)", cid)
            return
        if self._echoes_human(cid, result.text):
            rt.suppressed(timing)
            logger.info("ch%s suppressed a reply that parroted a human line verbatim", cid)
            return
        with rt.validation(timing):
            _violations = self._violations_for(result.text, entries,
                                               turn_id=timing.id if timing is not None else None)
        for _v in _violations:
            logger.info("validate: ch%s kind=%s detail=%s", cid, _v.kind, _v.detail)
        if _violations and self.validation_enforced:
            # Enforcement (Phase 5 stage 3): regenerate ONCE with the violations named, the same
            # shape as the ban pass above. A retry that still invents, or trips a send guard, is
            # dropped: silence over a confident fabrication.
            logger.info("validate-enforce: ch%s action=regen kinds=%s",
                        cid, ",".join(sorted({v.kind for v in _violations})))
            async with channel.typing():
                result = await rt.generate(timing, "validation_retry", agentmod.run(
                    self.llm, system + validation_note(_violations), user_msgs,
                    self.enabled_tools, ctx, allow_silence=allow_silence,
                    max_rounds=self.max_rounds, kind="regen"
                ))
                turn_tools |= set(result.tools or ())
            if not result.text:
                return
            if (self._violates_ban(result.text) or self._too_repetitive(cid, result.text)
                    or self._echoes_human(cid, result.text)):
                rt.suppressed(timing)
                logger.info("validate-enforce: ch%s action=dropped reason=guard", cid)
                return
            with rt.validation(timing):
                _retry_violations = self._violations_for(result.text, entries,
                                                         turn_id=timing.id if timing is not None else None)
            for _v in _retry_violations:
                logger.info("validate: ch%s kind=%s detail=%s", cid, _v.kind, _v.detail)
            if _retry_violations:
                rt.suppressed(timing)
                logger.info("validate-enforce: ch%s action=dropped kinds=%s",
                            cid, ",".join(sorted({v.kind for v in _retry_violations})))
                return
        # Supersession (wired 2026-12-09, shadow first): judge the messages that
        # arrived during generation as a batch against the final draft. Shadow
        # mode logs the decision and sends as today; enforcement (config flag,
        # ships off) regenerates ONCE on a clear correction. Evaluated once,
        # here, before any send: a multipart reply that has started is never
        # regenerated, and a regenerated draft is not re-evaluated.
        _delta = delta_since(self.transcripts.recent(cid), _start_seq)
        if _delta:
            from types import SimpleNamespace as _NS
            _dobjs = [_NS(id=e.msg_id if e.msg_id is not None else e.seq,
                          user=e.user, content=e.content) for e in _delta]
            _dec = wired_decision(result.text or "", _dobjs)
            _label = _dec.action
            if _dec.action == "regenerate" and not self.supersession_enforced:
                _label = "would_regenerate"
            logger.info("supersede: ch%s turn=%s ask=%s window_start=%s delta=%s "
                        "decision=%s reason=%s correcting=%s subject=%s",
                        cid, timing.id if timing is not None else "-",
                        _ask_id, _window_start_id,
                        ",".join(str(d.id) for d in _dobjs), _label,
                        _dec.reason or "-", ",".join(str(i) for i in _dec.correcting_ids) or "-",
                        _dec.subject or "-")
            if _label == "regenerate":
                _fresh_msgs = build_user_messages(self.transcripts.recent(cid, self.transcript_n))
                async with channel.typing():
                    _regen = await rt.generate(timing, "supersede_retry", agentmod.run(
                        self.llm, system + (
                            "\n\nNote: newer messages arrived while you were writing that "
                            "correct the schedule. Write the reply again using the corrected "
                            "schedule from the latest messages."
                        ), _fresh_msgs, self.enabled_tools, ctx,
                        allow_silence=allow_silence, max_rounds=self.max_rounds,
                        kind="supersede"
                    ))
                turn_tools |= set(_regen.tools or ())
                if (_regen.text and not self._violates_ban(_regen.text)
                        and not self._too_repetitive(cid, _regen.text)
                        and not self._echoes_human(cid, _regen.text)):
                    result = _regen
                else:
                    logger.info("supersede: ch%s regen unusable; sending original draft", cid)
        _on_first_send = None
        if receipt_ts is not None:
            _bucket = "search" if "web_search" in turn_tools else "no_search"

            def _on_first_send(_ts=receipt_ts, _bucket=_bucket, _cid=cid):
                _delta = time.time() - _ts
                if 0 <= _delta <= 900:
                    logger.info("reply latency: ch%s receipt_to_first_send=%.1fs bucket=%s",
                                _cid, _delta, _bucket)

        if timing is not None:
            timing.decide()
        clean = await self._send_multi(channel, result.text, cap=target, on_first_send=_on_first_send, timing=timing)
        if clean and entries and not entries[-1].is_bot:
            # Plain-lane shadow: log the router's call on the trigger that produced
            # this reply, with the tools the full lane actually used. Never acted on.
            _eligible, _lane_reason = plain_eligible(entries[-1].content,
                                                     entries[-1].reply_to_text)
            logger.info("lane-shadow: ch%s eligible=%s reason=%s tools=%s",
                        cid, _eligible, _lane_reason, ",".join(sorted(turn_tools)) or "-")
        if consume_budget:
            self.budget.record_speak(cid)
        self.transcripts.add(cid, Entry(user="agent", content=clean, is_bot=True))
        if (getattr(channel, "guild", None) is not None
                and self.cfg.get("archive", "enabled", default=True)
                and self.cfg.get("archive", "log_bot_responses", default=True)):
            await asyncio.to_thread(self.msgstore.log, self.guild_id, cid, "agent", "agent",
                                    clean, "text", True)
        self._maybe_reflect(cid)   # live learning on the legacy path too, not just the send-chain path

    async def _emit_chain(self, channel, cid: str, system_first: str, messages_first: list[dict], *,
                          allow_silence: bool = False, consume_budget: bool = False,
                          force_first_tool: str | None = None, max_chain: int | None = None,
                          temperature: float | None = None,
                          timeout: float | None = None, timing=None) -> str | None:
        """Send a response as a CHAIN of independent messages instead of one pre-split block. Each turn runs
        the agent (with its own tool calls), sends ONE message, records it, then asks decide_followup whether
        to send another, up to max_chain. After the first turn the system+messages are rebuilt from the live
        transcript, so the model sees what it just said and any reply that landed mid-chain is folded in. If a
        human speaks in the channel mid-chain, on_message sets the cancel event and the chain wraps up after
        its current message. Returns the last message sent, or None if nothing was sent."""
        cap = self.chain_max if max_chain is None else max(int(max_chain), 1)
        ctx = ToolContext(self.cfg, self.store, self.msgstore, self.member_memory, self.quirks,
                          channel=channel, guild=self._tool_guild(channel), llm=self.llm, vision_llm=self.vision_llm)
        system, messages = system_first, messages_first
        sent = 0
        last_clean: str | None = None
        cancel = asyncio.Event()
        self._chain_cancel[cid] = cancel
        try:
            while sent < cap:
                if cancel.is_set():  # a human spoke mid-chain: stop and hand back to the reactive path
                    break
                first = sent == 0
                async with channel.typing():
                    result = await rt.generate(timing, "chain", agentmod.run(
                        self.llm, system, messages, self.enabled_tools, ctx,
                        allow_silence=(allow_silence if first else False),
                        max_rounds=self.max_rounds,
                        force_first_tool=(force_first_tool if first else None),
                        temperature=temperature,
                        timeout=timeout,
                        kind="chain",
                    ))
                clean = _strip_control_tokens(result.text or "")
                if not clean:
                    break  # silence on the first turn, or a follow-up came up empty -> end the chain
                if self._too_repetitive(cid, clean):
                    rt.suppressed(timing)
                    logger.info("ch%s chain: suppressed near-duplicate, ending chain (anti-loop)", cid)
                    break
                if not first:  # brief human-like beat before a follow-up lands
                    await asyncio.sleep(min(1.5, 0.5 + len(clean) / 220))
                with rt.validation(timing):
                    _violations = self._violations_for(clean, self.transcripts.recent(cid, self.transcript_n),
                                                       turn_id=timing.id if timing is not None else None)
                for _v in _violations:
                    logger.info("validate: ch%s kind=%s detail=%s", cid, _v.kind, _v.detail)
                if _violations and self.validation_enforced:
                    # Chain path, stage 3 v1: drop the offending message and end the chain.
                    # (Regeneration lives on the single-shot path; the chain rebuilds its
                    # context every turn, so a dropped turn is the clean equivalent here.)
                    rt.suppressed(timing)
                    logger.info("validate-enforce: ch%s action=dropped kinds=%s",
                                cid, ",".join(sorted({v.kind for v in _violations})))
                    break
                if timing is not None:
                    timing.decide()
                await self._send(channel, clean, timing=timing)
                self.transcripts.add(cid, Entry(user="agent", content=clean, is_bot=True))
                if (getattr(channel, "guild", None) is not None
                        and self.cfg.get("archive", "enabled", default=True)
                        and self.cfg.get("archive", "log_bot_responses", default=True)):
                    await asyncio.to_thread(self.msgstore.log, self.guild_id, cid, "agent", "agent",
                                            clean, "text", True)
                if first and consume_budget:
                    self.budget.record_speak(cid)
                sent += 1
                last_clean = clean
                if sent >= cap:
                    break
                # Rebuild from the live transcript: folds in a reply that landed mid-chain and shows the model
                # its own just-sent line, so the next turn continues instead of repeating.
                present = self._present_users(cid)
                system = self._system_for(cid, channel, present or None) + _FOLLOWUP_TURN_HINT
                messages = build_user_messages(self.transcripts.recent(cid, self.transcript_n))
                if not await rt.generate(timing, "chain_decision",
                                         agentmod.decide_followup(self.llm, system, messages, sent, cap)):
                    break
        finally:
            self._chain_cancel.pop(cid, None)
        return last_clean

    # ---------- post-chain reflection (durable member learning) ----------
    def _too_repetitive(self, cid: str, text: str) -> bool:
        """True if `text` closely repeats something the bot said in its last few messages here. Guards the
        local model's mode-collapse loop (posting the same line over and over, sometimes with just a number
        changed) AND its template loop (same sentence skeleton with the name swapped, e.g. "X just slid in
        like the vibe decided to ..." fired at three different people). Catches high token overlap or any
        shared 5-word run against the last 6 bot messages."""
        def _w(s):
            return re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower()).split()
        words = _w(text)
        if len(words) < 4:
            return False
        cur, cur_runs = set(words), {" ".join(words[i:i + 5]) for i in range(max(1, len(words) - 4))}
        recent_bot = [e.content for e in self.transcripts.recent(cid, 12) if e.is_bot][-6:]
        for prev in recent_bot:
            pw = _w(prev)
            if len(pw) < 4:
                continue
            if len(cur & set(pw)) / max(1, len(cur | set(pw))) >= 0.5:
                return True
            if cur_runs & {" ".join(pw[i:i + 5]) for i in range(max(1, len(pw) - 4))}:
                return True
        return False

    def _recent_phrase_bans(self, cid: str, limit: int = 14) -> list[str]:
        """2-3 word phrases the bot has already leaned on in its recent messages here.

        Persona rules like 'don't anchor on a catchphrase' do not hold on this model -- it invented
        "cube grim" and "the vibe" and made them the spine of nearly every message. A concrete,
        per-turn list of phrases it just used is a narrow instruction, which this model follows far
        better than a general principle. Cheap: no extra LLM call.
        """
        msgs = [e.content for e in self.transcripts.recent(cid, 14) if e.is_bot][-6:]
        return recent_phrase_bans(msgs, limit)

    def _question_directive(self, cid: str) -> str:
        """If the newest human line is a question aimed at the bot, say so explicitly for THIS turn.

        The standing 'answer direct questions' persona rule gets outvoted by everything else in the
        prompt (it answered 'you finally listening to game and general channels?' with a phone joke and
        no answer). Naming the actual question in the system prompt is narrow enough to stick.
        """
        last_human = next((e for e in reversed(self.transcripts.recent(cid, 6)) if not e.is_bot), None)
        if not last_human:
            return ""
        return question_directive_block(last_human.content or "")

    def _violations_for(self, text: str, entries, turn_id=None) -> list:
        """Draft-validation violations in `text` against `entries`; never raises."""
        try:
            findings = find_violations(text, entries, extra_names=self.name_aliases)
            for finding in findings:
                if finding.unclear:
                    # Stage-3 triage fields: the counter (discord_agent.triage)
                    # groups these lines by reason+revision over a rolling
                    # 7 days of distinct turn ids. turn_id is the reply_timing
                    # turn identity, so the lines join; "-" when a caller has
                    # no timing (those lines parse but never count).
                    logger.info("validate-unclear: kind=%s reason=%s turn=%s rev=%s ts=%s",
                                finding.kind, unclear_reason(finding), turn_id or "-",
                                VALIDATOR_REVISION,
                                datetime.now().astimezone().isoformat(timespec="seconds"))
            return [finding for finding in findings if not finding.unclear]
        except Exception:
            return []

    def _violates_ban(self, text: str) -> str | None:
        """First permanently-banned phrase present in `text`, or None.

        The cooldown list is injected into the prompt, but this model ignores it often enough that
        "cube grim" and "slid in" still came out in testing. Prompt bans are prevention; this is
        enforcement -- the caller regenerates once, then gives up rather than posting a known tic.
        """
        low = re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower())
        for phrase in self.banned_phrases:
            if phrase and phrase in low:
                return phrase
        return None

    def _load_greet_skeletons(self) -> list[str]:
        try:
            if not self._greet_skeleton_path.exists():
                return []
            raw = json.loads(self._greet_skeleton_path.read_text(encoding="utf-8"))
            return [str(s) for s in raw if str(s).strip()][-16:]
        except Exception as exc:
            logger.error("greet skeleton load failed: %s", exc)
            return []

    def _save_greet_skeletons(self) -> None:
        try:
            tmp = self._greet_skeleton_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._greet_skeletons[-16:]), encoding="utf-8")
            tmp.replace(self._greet_skeleton_path)
        except Exception as exc:
            logger.error("greet skeleton save failed: %s", exc)

    @staticmethod
    def _load_post_skeletons(path) -> dict[str, list[str]]:
        try:
            if not path.exists():
                return {}
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return {}
            return {str(k): [str(s) for s in v if str(s).strip()][-16:]
                    for k, v in raw.items() if isinstance(v, list)}
        except Exception as exc:
            logger.error("post skeleton load failed: %s", exc)
            return {}

    @staticmethod
    def _save_post_skeletons(path, store: dict[str, list[str]]) -> None:
        try:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({k: v[-16:] for k, v in store.items()}), encoding="utf-8")
            tmp.replace(path)
        except Exception as exc:
            logger.error("post skeleton save failed: %s", exc)

    @staticmethod
    def _load_riddle_state(path) -> dict | None:
        try:
            if not path.exists():
                return None
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or not raw.get("riddle"):
                return None
            return {"date": str(raw.get("date", "")), "riddle": str(raw["riddle"])[:600],
                    "answer": str(raw.get("answer", ""))[:200]}
        except Exception as exc:
            logger.error("riddle state load failed: %s", exc)
            return None

    @staticmethod
    def _save_riddle_state(path, state: dict | None) -> None:
        try:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(state), encoding="utf-8")
            tmp.replace(path)
        except Exception as exc:
            logger.error("riddle state save failed: %s", exc)

    @staticmethod
    def _riddle_reveal_block(state: dict | None) -> str:
        """The ground-truth block appended to the riddle-answer schedule's instruction: the
        riddle that was actually posted and the answer recorded at post time. Empty when no
        riddle is outstanding, leaving the schedule on its old behavior."""
        if not state or not state.get("riddle"):
            return ""
        block = ("\n\nGround truth for this post -- the riddle you actually posted most "
                 f"recently was:\n\"{state['riddle']}\"\n")
        if state.get("answer"):
            block += (f"Its answer, recorded when you posted it: {state['answer']}. Reveal THIS "
                      "riddle and THIS answer; do not substitute a different riddle.")
        else:
            block += "Reveal the answer to THIS riddle; do not substitute a different one."
        return block

    async def _capture_riddle_answer(self, text: str) -> None:
        """Persist a just-posted riddle and its answer. The model that wrote the riddle states
        the answer in one short line; if that call fails, the riddle is stored without an
        answer and the reveal still names the right riddle."""
        answer = ""
        try:
            res = await asyncio.to_thread(
                self.llm.complete,
                [{"role": "user", "content": (
                    "Here is a riddle you just posted:\n\n" + text[:1200] +
                    "\n\nState the answer to this riddle in one short line. "
                    "Only the answer, no explanation.")}],
                None, _CAPTURE_TEMPERATURE)
            lines = (res.get("content") or "").strip().splitlines()
            answer = lines[0].strip()[:200] if lines else ""
        except Exception:  # noqa: BLE001
            logger.exception("riddle answer capture failed; storing the riddle without an answer")
        self._riddle_state = {"date": time.strftime("%Y-%m-%d"), "riddle": text[:600],
                              "answer": answer}
        self._save_riddle_state(self._riddle_state_path, self._riddle_state)
        logger.info("riddle state stored for %s (answer captured: %s)",
                    self._riddle_state["date"], bool(answer))

    @staticmethod
    def _load_news_topics(path) -> list[str]:
        try:
            if not path.exists():
                return []
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or not isinstance(raw.get("topics"), list):
                return []
            return [str(t)[:60] for t in raw["topics"] if str(t).strip()][-20:]
        except Exception as exc:
            logger.error("news topics load failed: %s", exc)
            return []

    @staticmethod
    def _save_news_topics(path, topics: list[str]) -> None:
        try:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"topics": topics}), encoding="utf-8")
            tmp.replace(path)
        except Exception as exc:
            logger.error("news topics save failed: %s", exc)

    @staticmethod
    def _merge_news_topics(existing: list[str], new: list[str]) -> list[str]:
        """Rolling topic memory: new topics appended, exact repeats (case-insensitive) dropped,
        the whole list capped at the most recent 20."""
        seen = {t.lower() for t in existing}
        merged = list(existing)
        for t in new:
            t = t.strip()
            if t and t.lower() not in seen:
                seen.add(t.lower())
                merged.append(t[:60])
        return merged[-20:]

    @staticmethod
    def _news_steer_block(topics: list[str]) -> str:
        """The steer appended to the news digest's instruction: the topics recent digests
        already led with. Empty until the first digest has been captured."""
        if not topics:
            return ""
        return ("\n\nYour recent digests already covered these topics -- do not lead with them "
                "again today unless there is a major new development: " + "; ".join(topics) + ".")

    async def _capture_news_topics(self, text: str) -> None:
        """Persist the topics of a just-posted news digest. The model that wrote the digest
        lists its main topics in short phrases; if that call fails, nothing is stored and the
        next digest runs unsteered, as before."""
        try:
            res = await asyncio.to_thread(
                self.llm.complete,
                [{"role": "user", "content": (
                    "Here is a news digest you just posted:\n\n" + text[:2000] +
                    "\n\nList the main topics of this digest as short phrases, one per line. "
                    "Only the topics, no explanation.")}],
                None, _CAPTURE_TEMPERATURE)
            lines = (res.get("content") or "").strip().splitlines()
            topics = [re.sub(r"^[-*\d.)\s]+", "", ln).strip() for ln in lines]
            topics = [t for t in topics if t][:6]
        except Exception:  # noqa: BLE001
            logger.exception("news topics capture failed; leaving topic memory unchanged")
            return
        if not topics:
            return
        self._news_topics = self._merge_news_topics(self._news_topics, topics)
        self._save_news_topics(self._news_topics_path, self._news_topics)
        logger.info("news topics stored (%d in memory)", len(self._news_topics))

    @staticmethod
    def _load_news_format_history(path) -> list[str]:
        try:
            if not path.exists():
                return []
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or not isinstance(raw.get("history"), list):
                return []
            known = {fid for fid, _ in _NEWS_FORMATS}
            return [str(t) for t in raw["history"] if str(t) in known][-12:]
        except Exception as exc:
            logger.error("news format load failed: %s", exc)
            return []

    @staticmethod
    def _save_news_format_history(path, history: list[str]) -> None:
        try:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"history": history}), encoding="utf-8")
            tmp.replace(path)
        except Exception as exc:
            logger.error("news format save failed: %s", exc)

    @staticmethod
    def _pick_news_format(history: list[str]) -> str:
        """Least-recently-used format id: a format never used wins first, ties break in
        _NEWS_FORMATS order, so the rotation cycles through every format before repeating."""
        def last_used(fid: str) -> int:
            for i in range(len(history) - 1, -1, -1):
                if history[i] == fid:
                    return i
            return -1
        return min((fid for fid, _ in _NEWS_FORMATS), key=last_used)

    @staticmethod
    def _news_format_block(format_id: str) -> str:
        directive = dict(_NEWS_FORMATS).get(format_id, "")
        return ("\n\n" + directive) if directive else ""

    @staticmethod
    def _load_id_history(path, known: set[str]) -> list[str]:
        try:
            if not path.exists():
                return []
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or not isinstance(raw.get("history"), list):
                return []
            return [str(t) for t in raw["history"] if str(t) in known][-12:]
        except Exception as exc:
            logger.error("format history load failed: %s", exc)
            return []

    @staticmethod
    def _save_id_history(path, history: list[str]) -> None:
        try:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"history": history}), encoding="utf-8")
            tmp.replace(path)
        except Exception as exc:
            logger.error("format history save failed: %s", exc)

    @staticmethod
    def _pick_lru(ids: list[str], history: list[str]) -> str:
        """Least-recently-used id from ids: a never-used id wins first, ties break in list
        order, so the rotation cycles through every id before repeating."""
        def last_used(fid: str) -> int:
            for i in range(len(history) - 1, -1, -1):
                if history[i] == fid:
                    return i
            return -1
        return min(ids, key=last_used)

    @staticmethod
    def _format_block(formats: list, format_id: str) -> str:
        directive = dict(formats).get(format_id, "")
        return ("\n\n" + directive) if directive else ""

    def _greet_drop_tokens(self, match: dict) -> set[str]:
        """Name tokens of the greeted user, plus their alias group, stripped before skeletonizing
        so the same frame aimed at different people still collides."""
        toks = set(re.sub(r"[^a-z0-9 ]+", " ", str(match.get("user") or "").lower()).split())
        for group in self._identity_groups():
            if toks & group:
                toks |= group
        return toks

    async def _enforce_skeleton_variety(self, label: str, store: list[str], save,
                                        drop: set[str], channel, sch: dict, instruction: str,
                                        text: str, force_search: bool,
                                        temperature: float | None = None,
                                        timeout: float | None = None) -> str:
        """The skeleton guard, shared by every scheduled post type: if this post's skeleton
        matches one of the last 16 actually sent in its store, regenerate once with the repeated
        frame named; if the retry repeats a skeleton too, drop the post. Silence beats another
        copy of the same opening. Returns the text to send, or "" to drop."""
        skel = greeting_skeleton(text, drop)
        if len(skel.split()) >= 4 and skel in store:
            logger.info("schedule %s %s repeated skeleton %r; regenerating once",
                        sch.get("id"), label, skel)
            retry = await self._run_for_channel(
                channel,
                instruction + (f"\n\nYour draft opened with a frame you have already used: "
                               f"\"{skel}...\". Open a completely different way -- different first "
                               f"words, different shape, no version of that opening."),
                force_search=force_search, temperature=temperature, timeout=timeout)
            if not retry or self._violates_ban(retry):
                logger.info("schedule %s %s retry unusable; skipping the post",
                            sch.get("id"), label)
                return ""
            skel2 = greeting_skeleton(retry, drop)
            if len(skel2.split()) >= 4 and skel2 in store:
                logger.info("schedule %s %s retry repeated skeleton %r; skipping the post",
                            sch.get("id"), label, skel2)
                return ""
            text, skel = retry, skel2
        if len(skel.split()) >= 4:
            store.append(skel)
            save()
        return text

    async def _enforce_greeting_variety(self, channel, sch: dict, instruction: str, text: str,
                                        match: dict, force_search: bool) -> str:
        """The greeting instance of the skeleton guard, against the greeting store the nightly
        repetition measurement reads. Log lines keep their exact historical wording."""
        return await self._enforce_skeleton_variety(
            "greeting", self._greet_skeletons, self._save_greet_skeletons,
            self._greet_drop_tokens(match), channel, sch, instruction, text, force_search,
            temperature=_SCHEDULED_TEMPERATURE, timeout=_SCHEDULED_TIMEOUT)

    async def _enforce_post_variety(self, channel, sch: dict, instruction: str, text: str,
                                    force_search: bool) -> str:
        """The skeleton guard for time-based scheduled posts (news, riddles, bits), keyed by
        schedule id so each format is checked against its own recent openings."""
        kind = str(sch.get("id") or "scheduled")
        store = self._post_skeletons.setdefault(kind, [])
        return await self._enforce_skeleton_variety(
            "post", store,
            lambda: self._save_post_skeletons(self._post_skeleton_path, self._post_skeletons),
            set(), channel, sch, instruction, text, force_search,
            temperature=_SCHEDULED_TEMPERATURE, timeout=_SCHEDULED_TIMEOUT)

    def _echoes_human(self, cid: str, text: str) -> bool:
        """True if the reply parrots a recent human line back verbatim.

        Seen live: a member asked "you listening to me?" and the bot's post contained that exact line as its
        own sentence. The model treats the transcript as material to quote when it has nothing to add.
        Checks each line/sentence of the candidate against recent human messages.
        """
        def norm(s):
            return re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower()).strip()

        humans = {norm(e.content) for e in self.transcripts.recent(cid, 12) if not e.is_bot}
        humans = {h for h in humans if len(h.split()) >= 3}   # 1-2 word lines are coincidence, not echo
        if not humans:
            return False
        for piece in re.split(r"[\n.?!]+", text or ""):
            p = norm(piece)
            if len(p.split()) >= 3 and p in humans:
                return True
        return False

    def _maybe_reflect(self, cid: str) -> None:
        """After a conversational chain, sometimes reflect on it and durably record any new member facts.
        Throttled (per-channel cooldown + probability) and fired as a background task so it never adds
        latency to the reply. Skipped unless real humans were actually talking."""
        if not self.reflect_enabled:
            return
        now = time.monotonic()
        if now - self._last_reflect.get(cid, 0.0) < self.reflect_cooldown_s:
            return
        entries = self.transcripts.recent(cid, self.transcript_n)
        human_msgs = sum(1 for e in entries if not e.is_bot)
        if human_msgs < 3:  # not enough real conversation to learn anything durable
            return
        if random.random() >= self.reflect_prob:
            return
        self._last_reflect[cid] = now
        asyncio.create_task(self._reflect_after_chain(cid))

    async def _reflect_after_chain(self, cid: str) -> list[str]:
        """Reflection: extract durable facts from a channel's recent conversation and write them through the
        de-duplicating member memory (which updates the in-memory copy too, so later turns use them
        immediately). Returns the facts actually recorded. Best-effort; never raises into the caller."""
        try:
            entries = self.transcripts.recent(cid, self.transcript_n)
            present = {e.user for e in entries if not e.is_bot}
            if not present:
                return []
            evidence = "\n".join(
                f"{'agent' if e.is_bot else e.user}: {e.content}" for e in entries if e.content
            )
            known = self.member_memory.format_for_prompt(present)
            facts = await asyncio.to_thread(
                reflectmod.extract_member_facts, self.llm, evidence, known, sorted(present)
            )
            applied = reflectmod.apply_facts(self.member_memory, facts)
            if applied:
                logger.info("ch%s reflection recorded %d fact(s): %s", cid, len(applied), "; ".join(applied))
            return applied
        except Exception:  # noqa: BLE001
            logger.exception("post-chain reflection failed")
            return []

    # ---------- response scheduling (debounce + per-channel lock) ----------
    def _is_name_drop(self, text: str) -> bool:
        low = (text or "").lower()
        return any(alias in low for alias in self.name_aliases)

    async def _respond_now(self, channel, cid: str, allow_silence: bool, consume_budget: bool = False,
                           *, received=None, timing=None) -> None:
        # Per-channel lock serializes responses in a channel so two fast triggers can't overlap.
        if timing is None:
            timing = rt.ReplyTiming(received)
        outcome = None
        try:
            timing.requested = time.monotonic()
            async with self._locks[cid]:
                timing.acquired = time.monotonic()
                await self._respond(channel, cid, allow_silence=allow_silence,
                                    consume_budget=consume_budget, timing=timing)
        except BaseException as exc:
            outcome = rt.exception_outcome(exc)
            raise
        finally:
            timing.emit(outcome)

    async def _gate_embed_shadow(self, cid: str, entries: list) -> None:
        """Shadow embedding layer for the continuation gate: when the lexical layers
        abstain, embed the trigger against the recent lines and log the closest match.
        Fire-and-forget so it never adds latency to a reply; log-only until the bands
        are tuned on real traffic."""
        try:
            trig = entries[-1]
            prior = [e for e in entries[:-1] if (e.content or "").strip()][-12:]
            if not prior:
                return
            model = self.cfg.get("gate", "embed_model", default="nomic-embed-text")
            texts = [trig.content or ""] + [e.content for e in prior]
            vecs = await asyncio.to_thread(self.llm.embed, texts, model)
            if not vecs or len(vecs) != len(texts):
                logger.info("gate-embed: ch%s trigger=#%s unavailable", cid, trig.seq)
                return
            idx, cos, margin = best_embedding_match(vecs[0], vecs[1:])
            if idx < 0:
                return
            logger.info("gate-embed: ch%s trigger=#%s best=#%s cos=%.3f margin=%.3f verdict=%s",
                        cid, trig.seq, prior[idx].seq, cos, margin, embedding_verdict(cos, margin))
        except Exception:
            pass

    def _cancel_pending(self, cid: str) -> None:
        p = self._pending.pop(cid, None)
        if p and not p["task"].done():
            p["task"].cancel()

    def _signal_chain_stop(self, cid: str) -> None:
        """Ask an in-flight send-chain in this channel to stop after its current message (a human spoke)."""
        ev = self._chain_cancel.get(cid)
        if ev is not None:
            ev.set()

    def _schedule_response(self, channel, cid: str, allow_silence: bool, consume_budget: bool, *, received=None) -> None:
        # Debounce: coalesce a burst of fragmented messages into ONE reply after the channel goes quiet
        # for debounce_secs. Each new message cancels and restarts the wait, so it fires as soon as the
        # user pauses (not a fixed wait). A straggler that arrives after the reply already fired is just a
        # new trigger. Set debounce_seconds: 0 to disable.
        if self.debounce_secs <= 0:
            asyncio.create_task(self._respond_now(channel, cid, allow_silence, consume_budget,
                                                   timing=rt.ReplyTiming(received)))
            return
        prev = self._pending.get(cid)
        if prev and not prev["task"].done():
            prev["task"].cancel()
            allow_silence = allow_silence and prev["allow_silence"]     # a directed trigger (False) wins
            consume_budget = consume_budget and prev["consume_budget"]  # directed triggers don't spend budget
        task = asyncio.create_task(self._debounced_fire(channel, cid, allow_silence, consume_budget, received=received))
        self._pending[cid] = {"task": task, "allow_silence": allow_silence, "consume_budget": consume_budget}

    async def _debounced_fire(self, channel, cid: str, allow_silence: bool, consume_budget: bool, *, received=None) -> None:
        try:
            await asyncio.sleep(self.debounce_secs)
        except asyncio.CancelledError:
            return
        timing = rt.ReplyTiming(received)
        self._pending.pop(cid, None)
        try:
            recent = self.transcripts.recent(cid, 1)
        except Exception as exc:
            timing.emit(rt.exception_outcome(exc))
            raise
        if recent and recent[0].is_bot:  # don't talk over itself
            timing.emit("quiet")
            return
        await self._respond_now(channel, cid, allow_silence, consume_budget, timing=timing)

    def _post_context(self, channel, instruction: str):
        """Shared setup for a standalone channel post (schedules + inject): the cid, the system prompt scoped
        to whoever's relevant (present speakers + anyone named in the instruction, else the full roster), and
        a neutral trigger turn. The instruction goes into the SYSTEM prompt as a PRIVATE directive with hard
        anti-echo rules -- a user turn gets quoted/reacted-to by suggestible models (it leaked the raw inject
        text into the channel), whereas a system directive is treated as the bot's own goal."""
        cid = str(channel.id)
        present = self._present_users(cid) | self._names_in_text(instruction)
        system = self._system_for(cid, channel, present or None)
        system += (
            "\n\nYou are composing ONE standalone message to post in this channel right now, unprompted, as a "
            "normal member. Below is a PRIVATE directive for what your message should do or say. It is NOT a "
            "chat message and NOT from anyone in the channel. NEVER quote it, restate it, paraphrase it, "
            "react to it, or acknowledge being asked/instructed/prompted -- output ONLY the finished message "
            "itself, in your own voice, as if the idea were your own.\n\nPRIVATE DIRECTIVE: " + instruction
        )
        return cid, system, [{"role": "user", "content": "Write your message now."}]

    async def _run_for_channel(self, channel, instruction: str, force_search: bool = False,
                               temperature: float | None = None,
                               timeout: float | None = None) -> str | None:
        """Single-shot post for a channel (schedules + inject): returns the text for the caller to send.
        force_search makes the model web_search before writing (info/news posts grounded in current facts)."""
        _cid, system, seed = self._post_context(channel, instruction)
        ctx = ToolContext(self.cfg, self.store, self.msgstore, self.member_memory, self.quirks,
                          channel=channel, guild=self._tool_guild(channel), llm=self.llm, vision_llm=self.vision_llm)
        result = await agentmod.run(self.llm, system, seed, self.enabled_tools, ctx,
                                    allow_silence=False, max_rounds=self.max_rounds,
                                    force_first_tool=("web_search" if force_search else None),
                                    temperature=temperature, timeout=timeout, kind="scheduled")
        return result.text

    async def _chain_for_channel(self, channel, instruction: str, force_search: bool = False,
                                 temperature: float | None = None,
                                 timeout: float | None = None) -> str | None:
        """Send-chain version of _run_for_channel (schedules/inject when send_chain is on): posts the seed as
        a chain that sends + records itself, serialized with conversational replies via the per-channel lock
        so the two can't interleave. Returns the last message sent (or None)."""
        cid, system, seed = self._post_context(channel, instruction)
        async with self._locks[cid]:
            return await self._emit_chain(channel, cid, system, seed, allow_silence=False,
                                          force_first_tool=("web_search" if force_search else None),
                                          temperature=temperature, timeout=timeout)

    def _system_for(self, cid: str, channel, present: set | None = None) -> str:
        name = self.channel_names.get(cid) or getattr(channel, "name", "channel")
        digest = self.transcripts.global_digest(cid, self.channel_names)
        public = self._public_channel_ids() if self.style_samples else set()
        chatter = (self.msgstore.recent_chatter(set(self.channels_cfg), self.style_samples,
                                                include_channel_ids=public)
                   if self.style_samples and public else None)
        parts: dict[str, int] = {}
        system = build_system_prompt(
            self.persona_template,
            self.member_memory.format_identity(present),
            self.quirks.format_for_prompt(),
            name,
            digest,
            chatter=chatter,
            parts_out=parts,
        )
        logger.info(
            "prompt parts: total_chars=%d persona_chars=%d memory_chars=%d quirks_chars=%d chatter_chars=%d",
            parts.get("total_chars", 0), parts.get("persona_chars", 0), parts.get("memory_chars", 0),
            parts.get("quirks_chars", 0), parts.get("chatter_chars", 0),
        )
        bans = list(self.banned_phrases) + [p for p in self._recent_phrase_bans(cid)
                                            if p not in self.banned_phrases]
        system += phrase_cooldown_block(bans)
        system += self._question_directive(cid)
        return system

    def _present_users(self, cid: str) -> set:
        """Display names of the humans active in this channel's live transcript, for scoping which member
        profiles get injected (instead of dumping the whole roster every call)."""
        return {e.user for e in self.transcripts.recent(cid, self.transcript_n) if not e.is_bot}

    def _names_in_text(self, text: str) -> set:
        """Profiled names/aliases that literally appear in a string, so an inject or schedule that mentions
        a person pulls that person's profile in even if they haven't spoken."""
        low = (text or "").lower()
        found = set()
        for u in self.member_memory.data.get("users", []):
            for tok in [u.get("name", "")] + u.get("aliases", []):
                t = tok.lower().strip()
                if len(t) >= 3 and t in low:
                    found.add(t)
        return found

    # ---------- scheduler intent ----------
    @staticmethod
    def _schedule_wants_chain(sch: dict) -> bool:
        """Whether a scheduled post should use the multi-message send-chain. Off by default so long-form
        report schedules (and, conservatively, the presence monitor) stay single-shot; set \"chain\": true on
        a schedule to opt it in."""
        return bool(sch.get("chain", False))

    async def _on_schedule(self, sch: dict, match: dict | None = None) -> None:
        await _run_with_budget(self._on_schedule_run(sch, match), _SCHEDULED_RUN_BUDGET,
                               str(sch.get("id") or "?"))

    async def _on_schedule_run(self, sch: dict, match: dict | None = None) -> None:
        channel = self.get_channel(int(sch.get("channel_id", 0) or 0))
        if channel is None:
            logger.warning("schedule %s: channel not found", sch.get("id"))
            return
        instruction = sch.get("context") or sch.get("prompt") or sch.get("message") or ""
        if match:
            for k in ("user", "activity_name", "activity_type", "platform"):
                instruction = instruction.replace("{" + k + "}", str(match.get(k, "")))
            instruction = instruction.replace("{activity}", str(match.get("activity_name", "")))
            # Lead with the exact change that fired this so the post is about THAT, not a generic room
            # summary. The roster is demoted to clearly-labelled, do-not-recite background.
            event = self._presence_event_line(match)
            roster = getattr(self, "_presence_roster", "")
            roster_block = (
                "\n\nBackground only, who else is around right now (do NOT read this list out or turn it into a "
                "roll call; it's just so you can pull a same-game player in or react to who's actually "
                f"around):\n{roster}"
            ) if roster else ""
            instruction = f"{event}\n\n{instruction}{roster_block}"
            recent_bot = [e.content for e in self.transcripts.recent(str(channel.id), self.transcript_n)
                          if e.is_bot][-3:]
            if recent_bot:
                instruction += ("\n\nYou ALREADY posted these here recently. Do NOT repeat them or the same "
                                "kind of line/joke -- especially not another lurking / no-game roast. Take a "
                                "genuinely different angle:\n" + "\n".join(f"- {m}" for m in recent_bot))
        if str(sch.get("id") or "") == "riddle_time_answer":
            instruction += self._riddle_reveal_block(self._riddle_state)
        if str(sch.get("id") or "") == "daily news digest":
            instruction += self._news_steer_block(self._news_topics)
            self._pending_news_format = self._pick_news_format(self._news_format_history)
            instruction += self._news_format_block(self._pending_news_format)
        if str(sch.get("id") or "") == "ambient_format":
            self._pending_ambient_format = self._pick_lru(
                [fid for fid, _ in _AMBIENT_FORMATS], self._ambient_format_history)
            instruction += self._format_block(_AMBIENT_FORMATS, self._pending_ambient_format)
        if str(sch.get("id") or "") == "poll_time":
            instruction += "\n\n" + _POLL_DIRECTIVE
        force_search = bool(sch.get("force_search", False))
        if self.chain_enabled and self._schedule_wants_chain(sch):
            await self._chain_for_channel(channel, instruction, force_search=force_search,
                                          temperature=_SCHEDULED_TEMPERATURE, timeout=_SCHEDULED_TIMEOUT)
            return
        text = await self._run_for_channel(channel, instruction, force_search=force_search,
                                           temperature=_SCHEDULED_TEMPERATURE, timeout=_SCHEDULED_TIMEOUT)
        if not text:
            # An empty run used to end the schedule silently (a timeout or a hiccup in any
            # round reads as no text). Retry once before giving up, and say so in the log.
            logger.info("schedule %s produced no text; retrying once", sch.get("id"))
            text = await self._run_for_channel(channel, instruction, force_search=force_search,
                                               temperature=_SCHEDULED_TEMPERATURE,
                                               timeout=_SCHEDULED_TIMEOUT)
            if not text:
                logger.info("schedule %s outcome: no text after the retry; skipping the post",
                            sch.get("id"))
                return
        offender = self._violates_ban(text or "")
        if offender:
            # Scheduled posts are unprompted, so silence is a perfectly fine outcome: retry once with the
            # offender named, then drop the post rather than fire off another catchphrase message.
            logger.info("schedule %s used banned phrase %r; regenerating once", sch.get("id"), offender)
            text = await self._run_for_channel(
                channel,
                instruction + (f"\n\nDo NOT use the phrase \"{offender}\" or any variation of it -- you have "
                               f"overused it. Take a completely different angle and opening."),
                force_search=force_search,
                temperature=_SCHEDULED_TEMPERATURE, timeout=_SCHEDULED_TIMEOUT,
            )
            if self._violates_ban(text or ""):
                logger.info("schedule %s retry still used a banned phrase; skipping the post", sch.get("id"))
                return
        if not text:
            return
        if match:
            text = await self._enforce_greeting_variety(channel, sch, instruction, text, match,
                                                        force_search)
            if not text:
                logger.info("schedule %s outcome: dropped by the variety guard", sch.get("id"))
                return
        else:
            text = await self._enforce_post_variety(channel, sch, instruction, text,
                                                    force_search)
            if not text:
                logger.info("schedule %s outcome: dropped by the variety guard", sch.get("id"))
                return
        cid = str(channel.id)
        clean = await self._send_multi(channel, text)
        logger.info("schedule %s outcome: posted %d chars", sch.get("id"), len(clean or ""))
        self.transcripts.add(cid, Entry(user="agent", content=clean, is_bot=True))
        if self.cfg.get("archive", "enabled", default=True):
            await asyncio.to_thread(self.msgstore.log, self.guild_id, cid, "agent", "agent", clean, "text", True)
        _sid = str(sch.get("id") or "")
        if _sid == "riddle_time":
            await self._capture_riddle_answer(clean)
        elif _sid == "daily news digest":
            await self._capture_news_topics(clean)
            if self._pending_news_format:
                self._news_format_history = (
                    self._news_format_history + [self._pending_news_format])[-12:]
                self._save_news_format_history(self._news_format_path,
                                               self._news_format_history)
                logger.info("news format used: %s", self._pending_news_format)
                self._pending_news_format = None
        elif _sid == "ambient_format" and self._pending_ambient_format:
            self._ambient_format_history = (
                self._ambient_format_history + [self._pending_ambient_format])[-12:]
            self._save_id_history(self._ambient_format_path, self._ambient_format_history)
            logger.info("ambient format used: %s", self._pending_ambient_format)
            self._pending_ambient_format = None
        elif _sid == "riddle_time_answer" and self._riddle_state is not None:
            self._riddle_state = None
            self._save_riddle_state(self._riddle_state_path, None)

    async def _dm_allowed(self, message) -> bool:
        """DMs are answered for the owner and for members of the bot's server; anyone else is ignored."""
        if self.creator_id and str(message.author.id) == self.creator_id:
            return True
        guild = self._server()
        if guild is None:
            return False
        if guild.get_member(message.author.id) is not None:
            return True
        # The member cache is not complete right after a restart, so a cache miss is not proof
        # someone is outside the server. Ask Discord once; a successful fetch also fills the cache.
        fetch = getattr(guild, "fetch_member", None)
        if fetch is None:
            return False
        try:
            return await fetch(message.author.id) is not None
        except discord.HTTPException:
            return False

    def _server(self):
        try:
            return self.get_guild(int(self.guild_id))
        except (TypeError, ValueError):
            return None

    def _tool_guild(self, channel):
        """The server tools should scope to. In a DM the channel has no guild, so use the bot's server."""
        return getattr(channel, "guild", None) or self._server()

    def _public_channel_ids(self) -> set[str]:
        """Channels visible to @everyone. Fails closed: if the server can't be resolved, nothing."""
        from .tools import readable_channel_ids
        try:
            guild = self.get_guild(int(self.guild_id))
        except (TypeError, ValueError):
            guild = None
        if guild is None:
            return set()
        return readable_channel_ids(guild) or set()

    # ---------- commands ----------
    async def _handle_command(self, message: discord.Message, is_dm: bool) -> None:
        body = message.content[len(self.prefix):].strip()
        if not body:
            return
        parts = body.split()
        cmd, args = parts[0].lower(), parts[1:]
        is_owner = str(message.author.id) == self.creator_id

        if cmd == "inject":
            await self._cmd_inject(message, args, is_dm, is_owner)
        elif cmd == "refresh" and is_owner:
            self.member_memory.reload()
            self.quirks.reload()
            await message.reply("reloaded my memory and quirks.")
        elif cmd in ("sch_list", "schlist") and is_owner:
            ids = [s.get("id", "?") for s in self.scheduler.schedules if s.get("enabled", True)]
            await message.reply("Active schedules:\n" + "\n".join(f"- {i}" for i in ids))
        elif cmd in ("sch_test", "schtest") and is_owner and args:
            sch = next((s for s in self.scheduler.schedules if s.get("id") == args[0]), None)
            if sch is None:
                await message.reply(f"no schedule called '{args[0]}'. check !sch_list.")
            else:
                await message.reply(f"triggering {args[0]}...")
                await self._on_schedule(sch)
        elif cmd == "wipe" and is_owner:
            await self._cmd_wipe(message, args)
        elif cmd == "reflect" and is_owner:
            await self._cmd_reflect(message)

    async def _cmd_wipe(self, message, args) -> None:
        """MIB-style wipe. Scopes: context (default), quirks, all. Never touches the archive or member
        profiles (those are canonical/curated; edit server_context.json directly if you really mean to)."""
        scope = (args[0].lower() if args else "context")
        done = []
        if scope in ("context", "all"):
            self.transcripts.clear()
            self.budget.reset()
            done.append("live context + rhythm budget")
        if scope in ("quirks", "all"):
            n = self.quirks.wipe()
            done.append(f"{n} quirks (backed up to quirks.bak.json)")
        if not done:
            await message.reply("usage: !wipe [context|quirks|all]  (member profiles are not wiped here)")
            return
        await message.reply("neuralyzed: " + "; ".join(done) + ". starting fresh.")

    async def _cmd_reflect(self, message) -> None:
        """Owner: force a memory-reflection pass on THIS channel's recent transcript right now (bypasses the
        probability/cooldown gate) and report what got recorded, to validate the learning loop on demand."""
        cid = str(message.channel.id)
        entries = self.transcripts.recent(cid, self.transcript_n)
        if sum(1 for e in entries if not e.is_bot) < 1:
            await message.reply("nothing in this channel's recent memory to reflect on yet.")
            return
        async with message.channel.typing():
            applied = await self._reflect_after_chain(cid)
        if applied:
            await message.reply("recorded:\n" + "\n".join(f"- {a}" for a in applied))
        else:
            await message.reply("reflected, nothing new worth keeping.")

    async def _cmd_inject(self, message, args, is_dm, is_owner) -> None:
        if not (is_dm and is_owner):
            return  # silent: inject is owner+DM only
        if not args:
            await message.reply("that's not how this works. !inject <#channel|id> [--test] [--silent] <what to say>")
            return
        target_ref = args[0]
        flags = {a for a in args if a.startswith("--")}
        rest = [a for a in args[1:] if not a.startswith("--")]
        prompt = " ".join(rest).strip()
        channel = self._resolve_channel(target_ref)
        if channel is None:
            await message.reply(f"`{target_ref}`? no idea what that is. give me the channel id or pick it "
                                f"from the # list so it links.")
            return
        if not prompt:
            await message.reply("inject what? you gave me a channel and no words.")
            return
        # --test (preview, never sent) and --silent (send but don't record) stay on the single-shot path;
        # a normal inject uses the send-chain when it's enabled.
        if "--test" in flags:
            text = await self._run_for_channel(channel, prompt)
            if not text:
                await message.reply("tried, came up empty. that prompt did me no favors.")
                return
            await message.reply(f"preview for #{getattr(channel, 'name', target_ref)} (not sent):\n"
                                f"{_strip_control_tokens(text)}")
            return
        if self.chain_enabled and "--silent" not in flags:
            last = await self._chain_for_channel(channel, prompt)
            if not last:
                await message.reply("tried, came up empty. that prompt did me no favors.")
                return
            await message.reply("done. it's live in there.")
            return
        text = await self._run_for_channel(channel, prompt)
        if not text:
            await message.reply("tried, came up empty. that prompt did me no favors.")
            return
        clean = await self._send_multi(channel, text)
        if "--silent" not in flags:
            self.transcripts.add(str(channel.id), Entry(user="agent", content=clean, is_bot=True))
            if self.cfg.get("archive", "enabled", default=True):
                await asyncio.to_thread(self.msgstore.log, self.guild_id, str(channel.id),
                                        "agent", "agent", clean, "text", True)
        await message.reply("done. it's live in there.")

    # ---------- helpers ----------
    def _split_into_messages(self, text: str, cap: int = 3) -> list[str]:
        """Split a conversational reply into up to `cap` messages on a --- separator: a run of 3+ dashes
        standing alone on its own line OR surrounded by whitespace inline (en/em dashes count too). Extra
        parts beyond the cap merge into the last. Used by chat, injects, and scheduled posts alike."""
        raw = (text or "").strip()
        parts = [p.strip() for p in _MSG_SEP_RE.split(raw)]
        parts = [p for p in parts if p]
        if not parts:
            return [raw]
        if len(parts) > cap:
            parts = parts[: cap - 1] + ["\n\n".join(parts[cap - 1:])]
        return parts

    @staticmethod
    def _msg_count_directive(n: int) -> str:
        """Per-reply instruction telling the model how many messages to send (count chosen upstream by the
        configured weights). Paired with a hard cap at the send layer so it can never exceed n."""
        if n <= 1:
            return ("\n\nFORMAT for this reply: send it as a SINGLE message. Do NOT use the --- separator; "
                    "one message only, even if it's short.")
        return (f"\n\nFORMAT for this reply: send EXACTLY {n} short messages, each separated by a line "
                f"containing only --- . Don't pad to hit the count; each message should earn its place.")

    def _resolve_channel(self, ref: str):
        """Resolve a channel from a <#id> mention, a raw id, or a #name / name (searches guilds)."""
        ref = (ref or "").strip()
        if ref.startswith("<#") and ref.endswith(">"):
            inner = ref[2:-1]
            return self.get_channel(int(inner)) if inner.isdigit() else None
        if ref.isdigit():
            return self.get_channel(int(ref))
        name = ref[1:] if ref.startswith("#") else ref
        for g in self.guilds:
            ch = discord.utils.get(g.text_channels, name=name)
            if ch:
                return ch
        return None

    def _clean(self, message: discord.Message) -> str:
        text = message.content or ""
        for m in message.mentions:
            text = text.replace(f"<@{m.id}>", "").replace(f"<@!{m.id}>", "")
        return text.strip()

    async def _caption_images(self, attachments) -> list[str]:
        descs: list[str] = []
        for att in (attachments or [])[:2]:
            if not (att.content_type or "").startswith("image/"):
                continue
            try:
                data = await att.read()
                b64 = base64.b64encode(data).decode()
                msg = [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this image in one short sentence for later reference."},
                        {"type": "image_url", "image_url": {"url": f"data:{att.content_type};base64,{b64}"}},
                    ],
                }]
                resp = await asyncio.to_thread(self.vision_llm.complete, msg, None, kind="vision")
                if resp.get("content"):
                    descs.append(resp["content"].strip())
            except Exception as exc:  # noqa: BLE001
                logger.debug("caption failed: %s", exc)
        return descs

    async def _send_multi(self, channel, text: str, cap: int = 3, on_first_send=None, *, timing=None) -> str:
        """Send a reply/post as up to `cap` messages, splitting on the --- separator so the bot can fire off
        a couple of texts in a row (conversation, injects, and scheduled posts all use this). Discord has no
        '---' rule, so a bare dash run is always our separator. Returns the cleaned joined text for the
        transcript/archive."""
        text = _strip_control_tokens(text)
        parts = self._split_into_messages(text, cap)
        _fired = False

        def _once():
            nonlocal _fired
            if not _fired:
                _fired = True
                on_first_send()

        for i, part in enumerate(parts):
            if i:  # brief human-like gap + typing before each follow-up message
                async with channel.typing():
                    await asyncio.sleep(min(1.5, 0.5 + len(part) / 220))
            await self._send(channel, part, on_first_send=_once if on_first_send else None, timing=timing)
        return "\n".join(parts)

    async def _send(self, channel, text: str, on_first_send=None, *, timing=None) -> None:
        text = _strip_control_tokens(text)
        for chunk in self._chunks(text, self.max_len):
            try:
                await channel.send(chunk)
                if timing is not None:
                    timing.sent_chunk()
                if on_first_send:
                    on_first_send()
            except discord.DiscordException as exc:
                if timing is not None:
                    timing.send_failed()
                logger.error("send failed: %s", exc)
                break

    @staticmethod
    def _chunks(text: str, size: int):
        text = text.strip()
        while text:
            if len(text) <= size:
                yield text
                return
            cut = text.rfind("\n", 0, size)
            if cut <= 0:
                cut = size
            yield text[:cut]
            text = text[cut:].lstrip()
