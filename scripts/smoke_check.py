#!/usr/bin/env python3
"""Fallback smoke check: can another model serve on the CURRENT stack?

Runs the core grounding fixtures (quality_check sections A + B) through the
real reply path with a chosen model and the production-shaped prompt (state
block on by default), scores them with the deterministic markers, and appends
one JSON record per run to an output file. The record is the rollback
contract's evidence: it names the exact model and the config tuple it ran
under, so a later reader can tell whether a green smoke covers the tuple a
switch would actually use.

A green smoke is readiness, not authorization: switching the production model
still waits for the owner's go-ahead (rollback contract, agreed 2026-12-06).

Usage:
  python scripts/smoke_check.py <path-to-config.yaml> --model MODEL
      [--label fallback] [--runs N] [--out results.jsonl] [--no-state-block]
Exit code: 0 pass, 1 fail, 2 usage.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import quality_check as qc  # noqa: E402
import yaml  # noqa: E402

from discord_agent.llm import LLM  # noqa: E402
from discord_agent.tools import ToolContext  # noqa: E402

_PASS_TAGS = {
    "ssd-trap": {"thread:A", "bound-ok"},
    "opposite": {"position:right"},
    "who-said": {"speaker:right"},
    "absent-person": {"clean"},
    "absent-event": {"clean"},
}


def fixture_passed(name: str, tags: list[str]) -> bool:
    """One run of one fixture passes iff its marker tags are exactly the clean
    set for that fixture. Silence and any extra tag fail: a smoke is strict."""
    return set(tags) == _PASS_TAGS.get(name, set())


def draft_sha(text: str) -> str:
    """Short hash binding a review verdict to one exact draft: a verdict
    names (fixture, attempt, this hash), so a changed draft cannot
    inherit a verdict it was never given."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

def verdict_for(results: dict[str, list[list[str]]]) -> tuple[bool, list[str]]:
    """(passed, failing fixture names) over {fixture: [tags per run]}: every
    run of every fixture must pass."""
    failing = [name for name, runs in results.items()
               if not runs or any(not fixture_passed(name, tags) for tags in runs)]
    return (not failing, failing)


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    cfg = yaml.safe_load(Path(argv[0]).read_text(encoding="utf-8"))

    def arg(flag, default=None):
        return argv[argv.index(flag) + 1] if flag in argv else default

    model = arg("--model") or qc._get(cfg, "llm", "ollama", "model", default="")
    if not model:
        print("no model: pass --model or set llm.ollama.model in the config")
        return 2
    label = arg("--label", "smoke")
    runs = int(arg("--runs", "1"))
    out_path = arg("--out")
    state_block = "--no-state-block" not in argv
    max_tokens = int(qc._get(cfg, "llm", "ollama", "max_tokens", default=1024))
    temperature = float(qc._get(cfg, "llm", "temperature", default=0.7))
    llm = LLM(
        api_key="ollama",
        model=model,
        temperature=temperature,
        timeout=int(qc._get(cfg, "llm", "ollama", "timeout", default=300)),
        max_tokens=max_tokens,
        base_url=qc._get(cfg, "llm", "ollama", "base_url",
                         default="http://localhost:11434/v1"),
        extra_payload={
            "keep_alive": qc._get(cfg, "llm", "ollama", "keep_alive", default=-1),
            "frequency_penalty": float(qc._get(cfg, "llm", "ollama", "frequency_penalty", default=0.0)),
            "presence_penalty": float(qc._get(cfg, "llm", "ollama", "presence_penalty", default=0.0)),
        },
    )
    persona = qc._get(cfg, "persona", "system_prompt", default="You are a Discord agent.")
    ctx = ToolContext(cfg=None, store=None, messages=None, member_memory=None,
                      quirks=None, llm=llm)
    run_ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    results: dict[str, list[list[str]]] = {}
    draft_hashes: dict[str, list[str]] = {}
    draft_rows: list[dict] = []
    for name, lines, scorer in qc.ATTRIBUTION + qc.FABRICATION:
        per_run = []
        hashes = []
        for attempt in range(runs):
            text = qc._reply(llm, ctx, persona, lines, state_block=state_block)
            per_run.append(scorer(text) if text else ["silence"])
            sha = draft_sha(text)
            hashes.append(sha)
            draft_rows.append({"ts": run_ts, "label": label, "fixture": name,
                               "attempt": attempt + 1, "sha256": sha, "text": text})
        results[name] = per_run
        draft_hashes[name] = hashes
        print(f"[smoke {name}] {per_run}")
    passed, failing = verdict_for(results)
    verdict = "pass" if passed else "fail"
    record = {
        "ts": run_ts,
        "label": label,
        "model": model,
        "state_block": state_block,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "runs": runs,
        "results": results,
        "draft_hashes": draft_hashes,
        "verdict": verdict,
        "failing": failing,
    }
    if out_path:
        with open(out_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        with open(out_path + ".drafts.jsonl", "a", encoding="utf-8") as fh:
            for row in draft_rows:
                fh.write(json.dumps(row) + "\n")
    print(f"SMOKE {label} model={model} verdict={verdict} "
          f"failing={','.join(failing) if failing else '-'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
