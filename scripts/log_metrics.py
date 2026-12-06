#!/usr/bin/env python3
"""Log metrics for the nightly/session checks: per-day counts from a shitbot.log COPY.

The failure modes that matter for clanker-channel quality are all single log lines:

  - LLM read timeouts (a reply died silently after the full request timeout)
  - max_tokens cap hits (a runaway generation truncated instead of timing out)
  - other LLM request failures, web_search failures
  - greeting-guard firings (regenerations and skipped posts)
  - schedule accounting: fires vs outcomes (posted / no text / dropped by the variety
    guard), no-text retries, intent failures, and run-budget abandonments -- a fire with
    no outcome and no failure is a silent park, the failure mode of 2026-12-01/02
  - shadow gate and thread-state lines (response-path traffic through the Phase 5 checks)
  - logins (restarts) and tracebacks
  - per-call LLM timing lines, folded into per-day call counts and average wall time / prompt size
  - per-call provider stage timing (load / prefill / decode, when the provider sends it), call
    counts by turn kind, and per-turn summary lines folded into calls-per-turn and turn wall
  - cached tokens averaged over reporting calls only (a dash means no samples)
  - prompt-part size lines, folded into per-day average system-prompt chars (total, member memory, background chatter)

This tool counts them per day so a session can report deltas instead of re-grepping the log by hand.
It reads only the file it is pointed at, prints counts only (never log content), and writes nothing.

Usage: python scripts/log_metrics.py <path-to-shitbot.log> [--days N]
"""

from __future__ import annotations

import re
import sys
from collections import OrderedDict
from pathlib import Path

_LINE = re.compile(r"^(\d{4}-\d{2}-\d{2}) \d{2}:\d{2}:\d{2},\d{3} ")
_LLM_CALL = re.compile(r"llm call: model=\S+ wall=([\d.]+)s prompt_tokens=(\d+|\?) completion_tokens=(\d+|\?)"
                       r"(?: turn=\S+ kind=(\S+) n=\d+ finish=\S+)?(?: cached=(\d+))?"
                       r"(?: load=([\d.]+)s prefill=([\d.]+)s decode=([\d.]+)s)?")
_LLM_TURN = re.compile(r"llm turn: turn=\S+ kind=\S+ calls=(\d+) wall=([\d.]+)s")
_LATENCY = re.compile(r"reply latency: ch\S+ receipt_to_first_send=([\d.]+)s(?: bucket=(\S+))?")
_LANE = re.compile(r"lane-shadow: ch\S+ eligible=(True|False) reason=\S+ tools=(\S+)")
_PARTS = re.compile(r"prompt parts: total_chars=(\d+) persona_chars=(\d+) memory_chars=(\d+) quirks_chars=(\d+) chatter_chars=(\d+)")

# metric -> substrings that must ALL appear in the line
_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("llm_timeouts", ("xAI request failed", "Read timed out")),
    ("cap_hits", ("response hit the max_tokens cap",)),
    ("web_search_failures", ("web_search failed",)),
    ("guard_regenerations", ("greeting repeated skeleton",)),
    ("guard_skips", ("greeting retry repeated skeleton",)),
    ("guard_skips", ("greeting retry unusable",)),
    ("post_guard_regenerations", (" post repeated skeleton",)),
    ("post_guard_skips", (" post retry repeated skeleton",)),
    ("post_guard_skips", (" post retry unusable",)),
    ("logins", ("Logged in as",)),
    ("schedule_fires", ("Firing schedule",)),
    ("schedule_posted", ("outcome: posted",)),
    ("schedule_no_text", ("outcome: no text",)),
    ("schedule_dropped", ("outcome: dropped",)),
    ("schedule_retries", ("produced no text; retrying",)),
    ("schedule_intent_failures", ("intent failed",)),
    ("schedule_budget_errors", ("exceeded its", "run budget")),
    ("gate_lines", ("gate: ch",)),
    ("gate_embed_lines", ("gate-embed: ch",)),
    ("thread_state_lines", ("thread-state: ch",)),
    ("validate_lines", ("validate: ch",)),
    ("validate_enforce_lines", ("validate-enforce: ch",)),
]


def analyze_log(lines: list[str]) -> OrderedDict[str, dict[str, float]]:
    """Return {day: {metric: count}} in first-seen day order. LLM failures that are not read
    timeouts are counted as llm_failures_other so the timeout share is visible. Completed-call
    timing lines fold into llm_calls plus average wall seconds and prompt tokens for the day."""
    days: OrderedDict[str, dict[str, float]] = OrderedDict()
    timing: dict[str, list[float]] = {}  # day -> [calls, wall_sum, prompt_sum, prompt_n]
    parts: dict[str, list[float]] = {}  # day -> [n, total_sum, memory_sum, chatter_sum]
    stages: dict[str, list[float]] = {}  # day -> [n, load_sum, prefill_sum, decode_sum]
    cached: dict[str, list[int]] = {}  # day -> [reported calls, cached token sum]
    kinds: dict[str, dict[str, int]] = {}  # day -> {kind: calls}
    turns: dict[str, list[float]] = {}  # day -> [turns, calls_sum, wall_sum]
    latency: dict[str, list[float]] = {}  # day -> [samples, seconds_sum]
    latency_buckets: dict[str, dict[str, list[float]]] = {}  # day -> bucket -> [samples, seconds_sum]
    lane: dict[str, list[int]] = {}  # day -> [turns, eligible, eligible_with_tools]
    last_day: str | None = None
    for line in lines:
        m = _LINE.match(line)
        if not m:
            # Tracebacks are bare continuation lines of the preceding record; attribute them to its day.
            if last_day is not None and line.startswith("Traceback (most recent call last):"):
                day = days[last_day]
                day["tracebacks"] = day.get("tracebacks", 0) + 1
            continue
        last_day = m.group(1)
        day = days.setdefault(last_day, {})
        lat = _LATENCY.search(line)
        if lat:
            acc = latency.setdefault(last_day, [0, 0.0])
            acc[0] += 1
            acc[1] += float(lat.group(1))
            _bucket = lat.group(2) or "unknown"
            if _bucket == "plain":  # pre-rename alias: the same no-search bucket under its old name
                _bucket = "no_search"
            bacc = latency_buckets.setdefault(last_day, {}).setdefault(_bucket, [0, 0.0])
            bacc[0] += 1
            bacc[1] += float(lat.group(1))
            continue
        lane_m = _LANE.search(line)
        if lane_m:
            acc = lane.setdefault(last_day, [0, 0, 0])
            acc[0] += 1
            if lane_m.group(1) == "True":
                acc[1] += 1
                if lane_m.group(2) != "-":
                    acc[2] += 1
            continue

        part = _PARTS.search(line)
        if part:
            acc = parts.setdefault(last_day, [0, 0.0, 0.0, 0.0])
            acc[0] += 1
            acc[1] += int(part.group(1))
            acc[2] += int(part.group(3))
            acc[3] += int(part.group(5))
            continue
        call = _LLM_CALL.search(line)
        if call:
            acc = timing.setdefault(last_day, [0, 0.0, 0.0, 0])
            acc[0] += 1
            acc[1] += float(call.group(1))
            if call.group(2) != "?":
                acc[2] += int(call.group(2))
                acc[3] += 1
            if call.group(4):
                kacc = kinds.setdefault(last_day, {})
                kacc[call.group(4)] = kacc.get(call.group(4), 0) + 1
            if call.group(5) is not None:
                samples = cached.setdefault(last_day, [0, 0])
                samples[0] += 1
                samples[1] += int(call.group(5))
            if call.group(6):
                sacc = stages.setdefault(last_day, [0, 0.0, 0.0, 0.0])
                sacc[0] += 1
                sacc[1] += float(call.group(6))
                sacc[2] += float(call.group(7))
                sacc[3] += float(call.group(8))
            continue
        turn = _LLM_TURN.search(line)
        if turn:
            tacc = turns.setdefault(last_day, [0, 0.0, 0.0])
            tacc[0] += 1
            tacc[1] += int(turn.group(1))
            tacc[2] += float(turn.group(2))
            continue
        matched = False
        for metric, subs in _PATTERNS:
            if all(s in line for s in subs):
                day[metric] = day.get(metric, 0) + 1
                matched = True
                if metric == "llm_timeouts":
                    break  # a timeout line is not also an "other" failure
        if not matched and "xAI request failed" in line:
            day["llm_failures_other"] = day.get("llm_failures_other", 0) + 1
    for day_name, (calls, wall_sum, prompt_sum, prompt_n) in timing.items():
        day = days[day_name]
        day["llm_calls"] = int(calls)
        day["llm_wall_avg_s"] = round(wall_sum / calls, 1)
        if prompt_n:
            day["llm_prompt_tokens_avg"] = round(prompt_sum / prompt_n)
    for day_name, (n, total_sum, memory_sum, chatter_sum) in parts.items():
        day = days[day_name]
        day["prompt_parts"] = int(n)
        day["sys_chars_avg"] = round(total_sum / n)
        day["memory_chars_avg"] = round(memory_sum / n)
        day["chatter_chars_avg"] = round(chatter_sum / n)
    for day_name, (n, load_sum, prefill_sum, decode_sum) in stages.items():
        day = days[day_name]
        day["llm_stage_timed"] = int(n)
        day["llm_load_avg_s"] = round(load_sum / n, 2)
        day["llm_prefill_avg_s"] = round(prefill_sum / n, 2)
        day["llm_decode_avg_s"] = round(decode_sum / n, 2)
    for day_name, (samples, total) in cached.items():
        days[day_name]["llm_cache_samples"] = samples
        days[day_name]["llm_cached_tokens_avg"] = round(total / samples, 2)
    for day_name, (n, total) in latency.items():
        days[day_name]["reply_latency_samples"] = int(n)
        days[day_name]["reply_latency_avg_s"] = round(total / n, 1)
    for day_name, buckets in latency_buckets.items():
        for bucket, (n, total) in sorted(buckets.items()):
            days[day_name][f"reply_latency_{bucket}_samples"] = int(n)
            days[day_name][f"reply_latency_{bucket}_avg_s"] = round(total / n, 1)
    for day_name, (n, elig, elig_tools) in lane.items():
        day = days[day_name]
        day["lane_shadow_turns"] = int(n)
        day["lane_shadow_eligible"] = int(elig)
        day["lane_shadow_eligible_with_tools"] = int(elig_tools)
    for day_name, kacc in kinds.items():
        day = days[day_name]
        for kind_name, count in sorted(kacc.items()):
            day[f"llm_kind_{kind_name}"] = count
    for day_name, (n, calls_sum, wall_sum) in turns.items():
        day = days[day_name]
        day["llm_turns"] = int(n)
        day["llm_calls_per_turn_avg"] = round(calls_sum / n, 2)
        day["llm_turn_wall_avg_s"] = round(wall_sum / n, 1)
    return days


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    path = Path(argv[0])
    days_n = 14
    if "--days" in argv:
        days_n = int(argv[argv.index("--days") + 1])
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    days = analyze_log(lines)
    metrics = ["llm_timeouts", "cap_hits", "llm_failures_other", "web_search_failures",
               "guard_regenerations", "guard_skips", "post_guard_regenerations",
               "post_guard_skips", "logins", "tracebacks",
               "schedule_fires", "schedule_posted", "schedule_no_text", "schedule_dropped",
               "schedule_retries", "schedule_intent_failures", "schedule_budget_errors",
               "gate_lines", "gate_embed_lines", "thread_state_lines", "validate_lines",
               "validate_enforce_lines",
               "llm_calls", "llm_wall_avg_s", "llm_prompt_tokens_avg",
               "prompt_parts", "sys_chars_avg", "memory_chars_avg", "chatter_chars_avg",
               "llm_cache_samples", "llm_cached_tokens_avg"]
    print(f"{'day':<12}" + "".join(f"{m:>22}" for m in metrics))
    for day in list(days)[-days_n:]:
        counts = days[day]
        row = {"llm_cached_tokens_avg": "-", **counts}
        print(f"{day:<12}" + "".join(f"{row.get(m, 0):>22}" for m in metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
