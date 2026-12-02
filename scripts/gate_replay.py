#!/usr/bin/env python3
"""Gate replay: run the shadow continuation gate over a recorded archive, offline.

This is a check tool, not part of the bot. It reads a COPY of the archive, never writes to
live state, and never calls a model or the network. The gate has been logging shadow
verdicts since 2026-12-01, but live traffic is too thin to tune it; this replays the gate
over busy recorded days so its behavior on real conversation can be measured:

- every human message with at least one prior line in its channel is replayed as a gate
  trigger, over a window of the preceding lines in that channel (the same shape the live
  gate sees: the in-memory transcript, oldest first, trigger last);
- the verdict distribution (anchored by which layer, or abstain) is the headline number:
  an abstain rate near 100% means the gate would never speak up; an anchor rate near 100%
  means it guesses at everything. Neither extreme is usable.
- anchor distance (how many lines back the anchor sits) shows whether the gate mostly
  finds the obvious previous line or reaches deeper into the thread.

Known limits: the archive does not record Discord reply edges, so the gate's strongest
layer (reply) can never fire here; live gate logs remain the only source for it. Speaker
names are used in memory only, because the mention layer matches them against message
text exactly as the live gate does. Output is counts only: no message text, no names,
no ids.

    python scripts/gate_replay.py --archive guild.jsonl [--days 7] [--window 16]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from discord_agent.context import Entry, find_anchor  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", required=True)
    ap.add_argument("--days", type=float, default=7.0)
    ap.add_argument("--window", type=int, default=16)
    args = ap.parse_args()

    rows: list[dict] = []
    with open(args.archive, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    if not rows:
        print("no rows in archive")
        return 1
    stamps = [str(r.get("timestamp") or "") for r in rows]
    newest = max(stamps)
    cutoff = (datetime.fromisoformat(newest) - timedelta(days=args.days)).isoformat()

    by_channel: dict[str, list[dict]] = {}
    for r in rows:
        if str(r.get("timestamp") or "") < cutoff:
            continue
        if not (r.get("message") or "").strip():
            continue
        by_channel.setdefault(str(r.get("channel_id")), []).append(r)

    verdicts: Counter = Counter()
    distances: Counter = Counter()
    triggers = 0
    for channel_rows in by_channel.values():
        channel_rows.sort(key=lambda r: str(r.get("timestamp") or ""))
        entries: list[Entry] = []
        for i, r in enumerate(channel_rows):
            entries.append(Entry(user=str(r.get("username") or "?"),
                                 content=str(r.get("message") or ""),
                                 is_bot=(r.get("username") == "agent"),
                                 seq=i + 1))
        for i, e in enumerate(entries):
            if e.is_bot or i == 0:
                continue
            window = entries[max(0, i - args.window + 1):i + 1]
            anchor, via, _score = find_anchor(window)
            triggers += 1
            verdicts[via] += 1
            if anchor is not None:
                distances[min(i - (anchor - 1), 10)] += 1

    print(f"gate replay: {triggers} human triggers, last {args.days:g} days, "
          f"window {args.window}")
    for via, n in verdicts.most_common():
        print(f"  {via}: {n} ({100.0 * n / max(triggers, 1):.1f}%)")
    anchored = sum(distances.values())
    if anchored:
        near = sum(n for d, n in distances.items() if d <= 2)
        print(f"  anchor distance: {near}/{anchored} within 2 lines back")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
