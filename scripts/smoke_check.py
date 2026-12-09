#!/usr/bin/env python3
"""Fallback smoke check: can another model serve on the CURRENT stack?

Runs the core grounding fixtures (quality_check sections A + B) through the
real reply path with a chosen model and the production-shaped prompt (state
block on by default), scores them with the deterministic markers, and appends
a versioned summary after syncing its companion draft records. Provenance
describes this smoke checkout, the observed model tag and the tools exposed
by the harness. An unresolved observation is recorded as null.

A green smoke is readiness, not authorization: switching the production model
still waits for the owner's go-ahead (rollback contract, agreed 2026-12-06).

Usage:
  python scripts/smoke_check.py <path-to-config.yaml> --model MODEL
      [--label fallback] [--runs N] [--out results.jsonl] [--no-state-block]
Exit code: 0 pass, 1 fail, 2 usage.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import quality_check as qc  # noqa: E402
import requests  # noqa: E402
import yaml  # noqa: E402
from smoke_markers import FIXTURES, SCHEMA_VERSION, digest_text, fixture_passed, publish  # noqa: E402

from discord_agent.llm import LLM  # noqa: E402
from discord_agent.tools import ToolContext  # noqa: E402


class SmokeLLM(LLM):
    """Observe the actual schema/choice argument on the existing reply path."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.tool_configs = []

    def complete(self, messages, tools=None, temperature=None, tool_choice="auto", timeout=None, kind=None):
        config = {"tools": [item["function"]["name"] for item in tools or ()],
                  "tool_choice": tool_choice if tools else None}
        if config not in self.tool_configs:
            self.tool_configs.append(config)
        return super().complete(messages, tools, temperature, tool_choice, timeout, kind)


def build_sha(root):
    """Only identify a clean tracked harness in its own repository."""

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.DEVNULL,
                                       timeout=5, text=True).strip()
    try:
        if Path(git("rev-parse", "--show-toplevel")).resolve() != root:
            return None
        git("ls-files", "--error-unmatch", "scripts/smoke_check.py")
        head = git("rev-parse", "--verify", "HEAD")
        if re.fullmatch("[0-9a-f]{40}", head) and not git("status", "--porcelain"):
            return head
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def model_digest(base, model):
    # Match the configured tag exactly (an omitted tag means :latest).
    name = model if ":" in model.rsplit("/", 1)[-1] else model + ":latest"
    endpoint = base.rstrip("/").removesuffix("/v1") + "/api/tags"
    try:
        response = requests.get(endpoint, timeout=3, allow_redirects=False)
        if response.status_code != 200:
            return None
        models = response.json()["models"]
        matches = [item.get("digest") for item in models if item["name"] == name]
        if len(matches) == 1 and isinstance(matches[0], str):
            value = matches[0].removeprefix("sha256:")
            if re.fullmatch("[0-9a-f]{64}", value):
                return value
    except (requests.RequestException, ValueError, TypeError, KeyError):
        pass
    return None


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
    if runs < 1:
        print("--runs must be positive", file=sys.stderr)
        return 2
    fixtures = qc.ATTRIBUTION + qc.FABRICATION
    if len(fixtures) != len(FIXTURES) or {f[0] for f in fixtures} != FIXTURES:
        raise ValueError("smoke fixture manifest mismatch")
    out_path = arg("--out")
    state_block = "--no-state-block" not in argv
    max_tokens = int(qc._get(cfg, "llm", "ollama", "max_tokens", default=1024))
    temperature = float(qc._get(cfg, "llm", "temperature", default=0.7))
    base = qc._get(cfg, "llm", "ollama", "base_url", default="http://localhost:11434/v1")
    llm = SmokeLLM(
        api_key="ollama",
        model=model,
        temperature=temperature,
        timeout=int(qc._get(cfg, "llm", "ollama", "timeout", default=300)),
        max_tokens=max_tokens,
        base_url=base,
        extra_payload={
            "keep_alive": qc._get(cfg, "llm", "ollama", "keep_alive", default=-1),
            "frequency_penalty": float(qc._get(cfg, "llm", "ollama", "frequency_penalty", default=0.0)),
            "presence_penalty": float(qc._get(cfg, "llm", "ollama", "presence_penalty", default=0.0)),
        },
    )
    root = Path(__file__).resolve().parents[1]
    initial_build = build_sha(root) if out_path else None
    initial_digest = model_digest(base, model) if out_path else None
    identity = {"schema_version": SCHEMA_VERSION, "run_id": uuid.uuid4().hex}
    persona = qc._get(cfg, "persona", "system_prompt", default="You are a Discord agent.")
    ctx = ToolContext(cfg=None, store=None, messages=None, member_memory=None,
                      quirks=None, llm=llm)
    run_ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    results: dict[str, list[list[str]]] = {}
    draft_hashes: dict[str, list[str]] = {}
    draft_rows: list[dict] = []
    for name, lines, scorer in fixtures:
        per_run = []
        hashes = []
        for attempt in range(runs):
            text = qc._reply(llm, ctx, persona, lines, state_block=state_block)
            per_run.append(scorer(text) if text else ["silence"])
            sha = digest_text(text)
            hashes.append(sha)
            draft_rows.append({**identity, "ts": run_ts, "label": label, "fixture": name,
                               "attempt": attempt + 1, "sha256": sha, "text": text})
        results[name] = per_run
        draft_hashes[name] = hashes
        print(f"[smoke {name}] {per_run}")
    passed, failing = verdict_for(results)
    verdict = "pass" if passed else "fail"
    record = {
        **identity,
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
        # A tag is mutable. Report stable pre/post observations, never infer a
        # digest from the alias, or a clean build from a dirty checkout.
        record["provenance"] = {
            "build_sha": initial_build if initial_build == build_sha(root) else None,
            "model_digest": initial_digest if initial_digest == model_digest(base, model) else None,
            "model_digest_source": "same configured Ollama tag before and after smoke",
            "tool_configs": llm.tool_configs or None,
        }
        publish(out_path, record, draft_rows)
    print(f"SMOKE {label} model={model} verdict={verdict} "
          f"failing={','.join(failing) if failing else '-'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
