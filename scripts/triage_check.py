#!/usr/bin/env python3
"""Offline stage-3 triage check: read a bot log, report review flags.

Usage: python scripts/triage_check.py <logfile>

Prints one JSON object per review flag (3+ distinct turns, same unclear
reason, rolling 7 days, one validator revision), then a summary line.
Read-only: the log is never modified and nothing here touches the bot.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from discord_agent.triage import parse_unclear, review_flags


def main(argv) -> int:
    if len(argv) != 2:
        print("usage: triage_check.py <logfile>", file=sys.stderr)
        return 2
    records, malformed = [], 0
    with open(argv[1], encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                rec = parse_unclear(line)
            except ValueError:
                malformed += 1
                continue
            if rec is not None:
                records.append(rec)
    flags = review_flags(records)
    for flag in flags:
        print(json.dumps(flag))
    print(json.dumps({"unclear_lines": len(records), "malformed": malformed,
                      "review_flags": len(flags)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
