"""Thin xAI (Grok) client. OpenAI-compatible chat-completions with native tool calling and vision.

Synchronous on purpose; the async agent calls it via asyncio.to_thread. Returns a normalized dict so the
rest of the code never touches the raw API shape.
"""

from __future__ import annotations

import contextvars
import json
import logging
import re
import time
import uuid
from typing import Any

import requests

from . import reply_timing as rt

logger = logging.getLogger(__name__)

# Per-turn call labeling for the timing log. agent.run opens a turn; every complete() inside it
# stamps its log lines with the turn id, the kind of work, and the call's ordinal in the turn, so a
# slow reply can be attributed from the log (which turn, which round, prefill vs decode) instead of
# guessed at from a bare average. Direct callers (vision, reflection) pass kind= instead and get a
# standalone label. ContextVar so concurrent turns on different channels never cross-label.
_CALL_CTX: contextvars.ContextVar[dict | None] = contextvars.ContextVar("llm_call_ctx", default=None)


def begin_turn(kind: str) -> tuple[dict, contextvars.Token]:
    """Open a labeled turn: returns (ctx, token); pass the token to end_turn when the turn ends.
    ctx accumulates the call count and the tool names dispatched, for the turn summary line."""
    ctx: dict = {"turn": uuid.uuid4().hex[:10], "kind": kind, "n": 0, "calls": 0, "tools": []}
    return ctx, _CALL_CTX.set(ctx)


def end_turn(token: contextvars.Token) -> None:
    _CALL_CTX.reset(token)

_DEFAULT_BASE_URL = "https://api.x.ai/v1"  # xAI (Grok). Ollama: http://<host>:11434/v1 (OpenAI-compatible)

_TOOLCALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _recover_tool_calls_from_text(content: str, tool_names: frozenset = frozenset()) -> tuple[list[dict], str]:
    """Recover tool calls a model emitted as TEXT instead of via the structured tool_calls field, and strip
    them from the content so nothing tool-ish leaks into a channel. Local models (Qwen3 via Ollama) do this
    intermittently when the server's parser misses their native format. Handles Hermes-style
    <tool_call>{"name":...,"arguments":{...}}</tool_call> blocks and a whole-content bare JSON tool object.
    Returns (tool_calls, cleaned_content). Only called when the structured field came back empty."""
    if not content:
        return [], content

    def _norm(obj) -> dict | None:
        if not isinstance(obj, dict) or not obj.get("name"):
            return None
        args = obj.get("arguments", obj.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
        return {"id": "", "name": obj["name"], "arguments": args if isinstance(args, dict) else {}}

    calls: list[dict] = []
    if "<tool_call>" in content:
        for m in _TOOLCALL_TAG_RE.finditer(content):
            try:
                c = _norm(json.loads(m.group(1)))
            except ValueError:
                c = None
            if c:
                calls.append(c)
        cleaned = _TOOLCALL_TAG_RE.sub("", content).replace("<tool_call>", "").replace("</tool_call>", "").strip()
        if calls:
            return calls, cleaned
        content = cleaned  # tags were malformed/unparsable; at least don't leak the raw tags

    stripped = content.strip().strip("`").strip()
    if stripped.startswith("{") and '"name"' in stripped and ('"arguments"' in stripped or '"parameters"' in stripped):
        try:
            c = _norm(json.loads(stripped))
        except ValueError:
            c = None
        if c:
            return [c], ""
    # Last-ditch: a model narrating a call as text like  toolname("a", "b")  on its own line. Positional args
    # can't be reliably mapped back to params, so just STRIP the line so it never posts (the missed call is
    # backfilled by reflection/enrichment). Whole-line, known tool names only, to avoid false positives.
    if tool_names:
        pat = re.compile(r"(?m)^\s*(?:" + "|".join(re.escape(n) for n in tool_names) + r")\s*\([^\n]*\)\s*$")
        if pat.search(content):
            content = pat.sub("", content).strip()
    return [], content


class LLM:
    def __init__(self, api_key: str, model: str, temperature: float = 0.7, timeout: int = 60,
                 base_url: str = _DEFAULT_BASE_URL, extra_payload: dict | None = None,
                 max_tokens: int | None = None) -> None:
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        # Optional per-response generation cap. On the local model this is the runaway guard: an uncapped
        # generation that falls into a repetition loop burns the whole request timeout and the reply dies
        # silently, while a capped one finishes (truncated) or fails fast. None = field omitted entirely.
        self.max_tokens = max_tokens
        self.url = base_url.rstrip("/") + "/chat/completions"
        # Provider-specific fields merged into every request payload (e.g. Ollama's keep_alive). Kept out
        # of the xAI path by default so we never send non-standard fields to Grok.
        self.extra_payload = dict(extra_payload or {})

    def embed(self, texts: list[str], model: str) -> list[list[float]] | None:
        """Batch embeddings from the same provider base URL (Ollama serves /embeddings
        alongside /chat/completions). Texts get the document prefix the nomic family
        expects. Returns None on any failure -- callers treat embeddings as optional."""
        url = self.url[: -len("/chat/completions")] + "/embeddings"
        try:
            resp = requests.post(
                url,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                json={"model": model, "input": ["search_document: " + t for t in texts]},
                timeout=30,
            )
            resp.raise_for_status()
            return [d["embedding"] for d in resp.json()["data"]]
        except Exception:
            return None

    def complete(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float | None = None,
        tool_choice: str = "auto",
        timeout: float | None = None,
        kind: str | None = None,
    ) -> dict:
        """Return {"content": str, "tool_calls": [{"id","name","arguments"}]}.

        `arguments` is a parsed dict. On error, returns content="" and no tool calls.
        `kind` labels a standalone call (vision, reflection) in the timing log; calls inside an
        agent.run turn are labeled by the turn context instead.
        """
        ctx = _CALL_CTX.get()
        if kind is not None:
            turn, label, n = "-", kind, 1
        elif ctx is not None:
            ctx["n"] += 1
            turn, label, n = ctx["turn"], ctx["kind"], ctx["n"]
        else:
            turn, label, n = "-", "direct", 1
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice
        payload.update(self.extra_payload)
        if self.max_tokens:
            payload["max_tokens"] = self.max_tokens

        span = rt.start_span("provider")
        outcome = "failed"
        join = rt.provider_join()
        started = time.monotonic()
        try:
            resp = requests.post(
                self.url,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                json=payload,
                timeout=self.timeout if timeout is None else timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]
            message = choice["message"]
            if choice.get("finish_reason") == "length":
                logger.warning("response hit the max_tokens cap (%s); output truncated", self.max_tokens)
            # Per-call timing and token counts, so slow calls can be attributed (prompt size vs
            # generation length vs raw slowness) from the log instead of guessed at. Ollama's
            # native stage durations ride along at the top level when the provider sends them
            # (nanoseconds): load / prefill / decode split the wall clock into the parts that
            # have different fixes. Absent fields are simply not logged.
            usage = data.get("usage") or {}
            extra = f" turn={turn} kind={label} n={n} finish={choice.get('finish_reason') or '-'}"
            details = usage.get("prompt_tokens_details") or {}
            if details.get("cached_tokens") is not None:
                extra += f" cached={details['cached_tokens']}"
            stages = []
            for field, name in (("load_duration", "load"), ("prompt_eval_duration", "prefill"),
                                ("eval_duration", "decode")):
                raw = data.get(field)
                if isinstance(raw, (int, float)):
                    stages.append(f"{name}={raw / 1e9:.2f}s")
            if stages:
                extra += " " + " ".join(stages)
            logger.info(
                "llm call: model=%s wall=%.1fs prompt_tokens=%s completion_tokens=%s%s",
                self.model,
                time.monotonic() - started,
                usage.get("prompt_tokens", "?"),
                usage.get("completion_tokens", "?"),
                extra + join,
            )
            outcome = "ok"
        except Exception as exc:  # noqa: BLE001 - surface as empty, caller decides
            outcome = "timeout" if isinstance(exc, (TimeoutError, requests.Timeout)) else "failed"
            logger.error("xAI request failed after %.1fs: %s (turn=%s kind=%s n=%d)%s",
                         time.monotonic() - started, exc, turn, label, n, join)
            return {"content": "", "tool_calls": []}
        finally:
            if span is not None:
                span.close(outcome)

        tool_calls = []
        for tc in message.get("tool_calls") or []:
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except (ValueError, KeyError):
                args = {}
            tool_calls.append({"id": tc.get("id", ""), "name": tc["function"]["name"], "arguments": args})

        content = message.get("content") or ""
        if "<think>" in content:
            # Reasoning models (e.g. Qwen3.8) emit <think>...</think> before the answer. Never show it in
            # chat: strip complete blocks and any stray tags (backstop alongside running in non-thinking mode).
            content = _THINK_RE.sub("", content)
            content = re.sub(r"</?think>", "", content).strip()
        # Fallback for local models that emit tool calls as TEXT (Qwen3 via Ollama) when the server parser
        # misses them: recover the call so the tool actually runs, and strip it so the raw call can't leak
        # into a channel. Only when the structured field is empty, so Grok's clean path is untouched.
        if not tool_calls:
            names = frozenset(t.get("function", {}).get("name", "") for t in (tools or [])) - {""}
            tool_calls, content = _recover_tool_calls_from_text(content, names)
        return {"content": content, "tool_calls": tool_calls}
