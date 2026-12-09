"""Stage-3 triage counter for validate-unclear log lines.

The rule (settled 2026-12-07/08): a validate-unclear hit never blocks and
never regenerates. Three or more DISTINCT turns carrying the same unclear
reason within a rolling 7 days, under one validator revision, trigger a
review -- not an auto-suspend, and enforcement stays off regardless.

This module is the offline half: it parses the emitted lines and reports
where the rule fires. Read-only; it never touches the send path.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta

PREFIX = "validate-unclear: "
WINDOW = timedelta(days=7)
THRESHOLD = 3
_FIELDS = ("kind", "reason", "turn", "rev", "ts")
_KV = re.compile(r"(\w+)=(\S+)")


def parse_unclear(line: str) -> dict | None:
    """One log line -> an unclear record, or None when the line is not an
    unclear line. Raises ValueError on a line that carries the prefix but
    not the full field set: a format change must fail loudly here rather
    than silently undercount reviews."""
    idx = line.find(PREFIX)
    if idx < 0:
        return None
    fields = dict(_KV.findall(line[idx + len(PREFIX):]))
    missing = [k for k in _FIELDS if k not in fields]
    if missing:
        raise ValueError(f"validate-unclear line missing fields: {missing}")
    try:
        ts = datetime.fromisoformat(fields["ts"])
        rev = int(fields["rev"])
    except ValueError as exc:
        raise ValueError(f"validate-unclear line has unparseable ts/rev: {exc}") from exc
    if ts.tzinfo is None:
        raise ValueError("validate-unclear line ts has no timezone")
    return {"kind": fields["kind"], "reason": fields["reason"],
            "turn": fields["turn"], "rev": rev, "ts": ts}


def review_flags(records) -> list[dict]:
    """Parsed unclear records -> review flags.

    One flag per burst: a (reason, revision) group flags when some rolling
    7-day window holds THRESHOLD distinct turns. Turns consumed by a flag
    start a fresh window, so a later separate burst flags again, while
    re-feeding the same lines reproduces exactly the same flags. Records
    without a real turn id ("-") cannot establish distinct turns and never
    count.
    """
    groups: dict[tuple, list] = {}
    for rec in records:
        if rec["turn"] == "-":
            continue
        groups.setdefault((rec["reason"], rec["rev"]), []).append(rec)
    flags = []
    for (reason, rev), recs in sorted(groups.items()):
        recs.sort(key=lambda r: r["ts"])
        window: list = []
        seen: set = set()
        for rec in recs:
            if rec["turn"] in seen:
                continue
            seen.add(rec["turn"])
            window.append(rec)
            cutoff = rec["ts"] - WINDOW
            window = [r for r in window if r["ts"] > cutoff]
            if len(window) >= THRESHOLD:
                flags.append({"reason": reason, "rev": rev,
                              "turns": [r["turn"] for r in window[:THRESHOLD]],
                              "window_start": window[0]["ts"].isoformat(),
                              "triggered_at": window[THRESHOLD - 1]["ts"].isoformat()})
                window = []
                seen = set()
    return flags
