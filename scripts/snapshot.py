"""Transfer-state snapshot: what is actually serving, in one generated file.

Written for a cold reader (a fresh session, the Dot, Claude) picking up the
bot without this week's context. Every field is read from something already
true somewhere -- the deploy stamp, the checkout, the bot log, the config,
the local model server, the smoke records, an explicit task list. If a field
cannot be verified it says so; a checkout hash is never dressed up as the
serving build.

Home (settled 2026-12-07): the canonical copy lives in the data dir
(S:\\shitbot-data\\snapshot.md), outside the repo. The write is atomic, and
`generated_at` (when this file was made) is kept separate from
`serving_verified_at` (when the serving state was last evidenced).

Usage: python scripts/snapshot.py [--data-dir DIR] [--repo-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

FALLBACK_MODEL = "shitbot-brain-q4"
SWITCH_NOTE = "A green smoke is readiness, not permission to switch."


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def assess_serving(stamp: dict | None, login_ts: float | None) -> tuple[str, str | None, str]:
    """(serving build label, verified_at iso, how). The chain of evidence is
    the deploy stamp (this head was deployed and the bot restarted) plus a
    login line after the stamp. Anything weaker is unverified."""
    if stamp and stamp.get("head") and login_ts and stamp.get("deployed_epoch"):
        if login_ts >= float(stamp["deployed_epoch"]):
            return stamp["head"], _iso(login_ts), "deploy stamp + login line after it"
    return "running build unverified", None, "no deploy stamp with a later login line"


def smoke_coverage(smoke: dict | None, serving_model: str, state_block: bool) -> str:
    """What the last smoke record actually covers of the serving tuple. Smoke
    records carry model and state_block but no build or tool config, so full
    coverage is never claimable from a record alone."""
    if not smoke:
        return "no smoke record found"
    if smoke.get("label") == "fallback" or smoke.get("model") != serving_model:
        return ("does not cover the serving model -- the last smoke exercised "
                f"{smoke.get('model') or 'an unnamed model'}")
    if smoke.get("state_block") != state_block:
        return "covers the serving model but not its state_block setting"
    return ("covers the serving model and state_block; build and tool config "
            "are not recorded in smoke records, so coverage is partial")


def build_snapshot(f: dict) -> str:
    serving, verified_at, how = assess_serving(f.get("stamp"), f.get("login_epoch"))
    lines = [
        "# Transfer-state snapshot",
        "",
        f"generated_at: {f['generated_at']}",
        f"serving_verified_at: {verified_at or 'unverified'}",
        "",
        "## Serving",
        f"- running build: {serving} (verified: {how})",
        f"- serving since: {f.get('login_iso') or 'unknown'}",
        f"- model: {f.get('serving_model') or 'unknown'}"
        + (f" (digest {f['serving_digest'][:12]}…)" if f.get("serving_digest") else ""),
        f"- state_block: {'on' if f.get('state_block') else 'off'}",
        f"- enforce_validation: {'on' if f.get('enforce_validation') else 'off'}",
        "",
        "## Checkout",
        f"- checkout HEAD: {f.get('checkout_head') or 'unknown'}",
    ]
    if f.get("checkout_head") and serving not in ("running build unverified", f["checkout_head"]):
        lines.append("- note: checkout and serving differ -- the bot was not "
                       "restarted onto the checkout build")
    smoke = f.get("smoke")
    lines += [
        "",
        "## Fallback",
        f"- model: {FALLBACK_MODEL}"
        + (f" (digest {f['fallback_digest'][:12]}…)" if f.get("fallback_digest") else " (not present)"),
        "- status: serves offline; not quality-ready",
        f"- note: {SWITCH_NOTE}",
        "",
        "## Last smoke",
    ]
    if smoke:
        lines.append(f"- {smoke.get('ts')} label={smoke.get('label')} "
                     f"model={smoke.get('model')} verdict={smoke.get('verdict')}")
    else:
        lines.append("- none recorded")
    lines.append(f"- coverage: {smoke_coverage(smoke, f.get('serving_model') or '', bool(f.get('state_block')))}")
    lines += ["", "## Open commitments"]
    tasks = f.get("tasks") or []
    if tasks:
        for t in tasks:
            lines.append(f"- [{t.get('owner', '?')}] {t.get('next', '')} ({t.get('link', '')})")
    else:
        lines.append("- none listed in snapshot-tasks.json")
    if f.get("notes"):
        lines += ["", "## Judgment (hand-written, carried verbatim)", "", f["notes"].rstrip()]
    lines.append("")
    return "\n".join(lines)


def _read_json(path: Path):
    try:
        # utf-8-sig: the deploy stamp is written by PowerShell, whose UTF-8
        # carries a BOM that plain utf-8 json parsing rejects.
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return None


def _ollama(base: str, route: str) -> dict | None:
    try:
        with urllib.request.urlopen(base.rstrip("/") + route, timeout=5) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def collect_facts(data_dir: Path, repo_dir: Path) -> dict:
    import yaml

    cfg = {}
    cfg_path = data_dir / "config.yaml"
    if cfg_path.exists():
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    llm = cfg.get("llm") or {}
    ollama_cfg = llm.get("ollama") or {}
    grounding = cfg.get("grounding") or {}
    serving_model = ollama_cfg.get("model") or ""
    base = (ollama_cfg.get("base_url") or "http://localhost:11434/v1").removesuffix("/v1")

    stamp = _read_json(data_dir / "deploy-stamp.json")
    head = None
    try:
        head = subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        head = None

    login_epoch = None
    log_path = Path(os.environ.get("SHITBOT_LOG", r"S:\shitbot-logs\shitbot.log"))
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-400:]:
            if "Logged in as" in line:
                try:
                    login_epoch = datetime.strptime(
                        line.split(",", 1)[0], "%Y-%m-%d %H:%M:%S").astimezone().timestamp()
                except Exception:
                    pass

    digests = {}
    for route in ("/api/ps", "/api/tags"):
        data = _ollama(base, route)
        for m in (data or {}).get("models") or []:
            name = (m.get("name") or "").split(":")[0]
            if name and m.get("digest"):
                digests.setdefault(name, m["digest"])

    smoke = None
    smoke_path = data_dir / "smoke-results.jsonl"
    if smoke_path.exists():
        rows = [ln for ln in smoke_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        if rows:
            try:
                smoke = json.loads(rows[-1])
            except Exception:
                smoke = None

    notes_path = data_dir / "snapshot-notes.md"
    return {
        "generated_at": _iso(datetime.now(timezone.utc).timestamp()),
        "stamp": stamp,
        "login_epoch": login_epoch,
        "login_iso": _iso(login_epoch) if login_epoch else None,
        "checkout_head": head,
        "serving_model": serving_model,
        "serving_digest": digests.get(serving_model),
        "fallback_digest": digests.get(FALLBACK_MODEL),
        "state_block": bool(grounding.get("state_block")),
        "enforce_validation": bool(grounding.get("enforce_validation")),
        "smoke": smoke,
        "tasks": _read_json(data_dir / "snapshot-tasks.json") or [],
        "notes": notes_path.read_text(encoding="utf-8") if notes_path.exists() else "",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("STORAGE_ROOT", r"S:\shitbot-data"))
    ap.add_argument("--repo-dir", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    data_dir = Path(a.data_dir)
    facts = collect_facts(data_dir, Path(a.repo_dir))
    out = Path(a.out) if a.out else data_dir / "snapshot.md"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(build_snapshot(facts), encoding="utf-8")
    os.replace(tmp, out)
    print(f"snapshot written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
