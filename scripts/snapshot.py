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
`serving_verified_at` (when the recorded startup was verified) and from
`serving_checked_at` (when the live-process probe completed; a skipped
probe says not checked and carries no timestamp). The serving claim
self-dates inline, so a reader never has to infer its age from the header.

Usage: python scripts/snapshot.py [--data-dir DIR] [--repo-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

FALLBACK_MODEL = "shitbot-brain-q4"
SWITCH_NOTE = "A green smoke is readiness, not permission to switch."

_STARTUP_RE = re.compile(r"startup: id=(\S+) build=(\S+) pid=(\d+)(?: created=(\S+))?")


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def assess_serving(stamp: dict | None, startups: list | None,
                   process: dict | None) -> dict:
    """Split verdict on the serving build, as a dict.

    last-verified: the deploy stamp NAMES the startup it verified (the
    deploy flow observes the startup line before publishing the stamp and
    records its id). That exact startup record must be present in the log,
    at or after the stamp's boundary_epoch, with a build equal to the stamp
    head; verified_at is the startup's readiness time, never the stamp time
    (the stamp is written after the restart it certifies). A later startup
    of the same build never inherits the stamp: the id will not match.

    still-serving: the named startup is also the latest startup AND a
    live-process probe matches its recorded pid AND the process creation
    time the startup recorded for itself -- a Windows FileTime integer
    compared exactly, never as a float and never inside a time window, so
    a reused pid created a fraction of a second later does not pass. A
    startup record without creation evidence keeps still-serving
    unverified. Anything weaker is unverified, with the reason named.

    serving_checked_at is when the live-process probe completed, taken from
    the process record the probe returned -- never generated_at, even when
    the two coincide, and not a precise timestamp of the OS read itself. It
    is set whenever a probe actually ran, whichever branch decides the
    verdict, so both the match and the unverified claim self-date. No
    process record means the probe was skipped: serving_checked stays False
    and no timestamp is invented for it."""
    out = {"build": "unverified", "verified_at": None,
           "verified_how": "", "serving_now": False, "serving_how": "",
           "startup_ts": None, "serving_checked": False,
           "serving_checked_at": None}
    if process:
        out["serving_checked"] = True
        checked_at = process.get("checked_at")
        if isinstance(checked_at, (int, float)):
            out["serving_checked_at"] = _iso(float(checked_at))
    if not stamp or not stamp.get("head"):
        out["verified_how"] = out["serving_how"] = "no deploy stamp"
        return out
    if stamp.get("boundary_epoch") is None or not stamp.get("startup_id"):
        reason = "deploy stamp predates startup binding"
        out["verified_how"] = out["serving_how"] = reason
        return out
    boundary = float(stamp["boundary_epoch"])
    records = startups or []
    bound = next((s for s in records if s["id"] == stamp["startup_id"]), None)
    if bound is None:
        reason = f"stamped startup {stamp['startup_id']} not found in the log"
        out["verified_how"] = out["serving_how"] = reason
        return out
    if bound["ts"] < boundary:
        reason = "stamped startup predates the deploy boundary"
        out["verified_how"] = out["serving_how"] = reason
        return out
    if bound["build"] != stamp["head"]:
        reason = (f"startup build {bound['build']} does not match "
                  f"deploy stamp {stamp['head']}")
        out["verified_how"] = out["serving_how"] = reason
        return out
    out["build"] = stamp["head"]
    out["verified_at"] = _iso(bound["ts"])
    out["startup_ts"] = bound["ts"]
    out["verified_how"] = (f"deploy stamp names startup {bound['id']}; its "
                           "readiness record matches the stamp head")
    current = records[-1] if records else None
    if current is None or current["id"] != bound["id"]:
        out["serving_how"] = (f"a later startup "
                              f"({current['id'] if current else 'none'}) is "
                              "not bound to a deploy stamp")
        return out
    if bound.get("created") is None:
        out["serving_how"] = ("verified startup record carries no process "
                              "creation time")
        return out
    if not process:
        out["serving_how"] = "live process not probed"
        return out
    if process.get("error") or process.get("create_ticks") is None:
        out["serving_how"] = "live process probe failed"
        return out
    if int(process.get("pid", -1)) != int(bound["pid"]):
        out["serving_how"] = "live process pid does not match the verified startup"
        return out
    if process.get("create_ticks") != bound["created"]:
        out["serving_how"] = ("live process creation time does not match the "
                              "verified startup (pid reuse)")
        return out
    out["serving_now"] = True
    out["serving_how"] = f"live process {bound['pid']} matches the verified startup"
    return out


def _probe_process(pid: int | None) -> dict | None:
    """Live-process fact for the still-serving check: {pid, create_ticks,
    checked_at}, the creation time as a Windows FileTime integer -- the same
    value, from the same OS source, that the bot recorded in its startup
    line, and checked_at the epoch instant the probe completed (not a
    precise timestamp of the OS read). Windows only (the generator's
    production home): no pid or another platform means the probe is skipped
    and returns None, so the snapshot says not checked with no timestamp. A
    probe that ran and failed returns an error record carrying its
    checked_at -- ran-and-failed is not skipped. A nonzero PowerShell exit
    is a failure even when stdout happens to parse: the exit is rejected
    before stdout is read, never after."""
    if not pid or sys.platform != "win32":
        return None
    expr = (f"(Get-Process -Id {int(pid)} -ErrorAction Stop)"
            ".StartTime.ToUniversalTime().ToFileTimeUtc()")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", expr],
                           capture_output=True, text=True, timeout=10)
        if r.returncode != 0:
            raise RuntimeError(f"process probe exited {r.returncode}")
        return {"pid": int(pid), "create_ticks": int(r.stdout.strip()),
                "checked_at": time.time()}
    except Exception:
        return {"pid": int(pid), "create_ticks": None,
                "checked_at": time.time(), "error": True}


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
    a = assess_serving(f.get("stamp"), f.get("startups"), f.get("process"))
    serving, verified_at = a["build"], a["verified_at"]
    since = _iso(a["startup_ts"]) if a["startup_ts"] else f.get("login_iso")
    checked_at = a["serving_checked_at"]
    if a["serving_now"]:
        serving_line = ("- Recorded startup matched the running process"
                        + (f" (process probe completed at {checked_at}; "
                           if checked_at
                           else " (probe completion time not recorded; ")
                        + f"{a['serving_how']})")
    elif checked_at:
        serving_line = (f"- Current serving unverified: {a['serving_how']}"
                        f" (process probe completed at {checked_at})")
    elif a["serving_checked"]:
        serving_line = (f"- Current serving unverified: {a['serving_how']}"
                        " (probe completion time not recorded)")
    else:
        serving_line = (f"- Current serving unverified: {a['serving_how']}"
                        " (not checked)")
    lines = [
        "# Transfer-state snapshot",
        "",
        f"generated_at: {f['generated_at']}",
        f"serving_verified_at: {verified_at or 'unverified'}",
        "serving_checked_at: "
        + (checked_at or ("not recorded" if a["serving_checked"]
                          else "not checked")),
        "",
        "## Serving",
        f"- last verified build: {serving} (verified: {a['verified_how']})",
        serving_line,
        f"- serving since: {since or 'unknown'}",
        f"- model: {f.get('serving_model') or 'unknown'}"
        + (f" (digest {f['serving_digest'][:12]}…)" if f.get("serving_digest") else ""),
        f"- state_block: {'on' if f.get('state_block') else 'off'}",
        f"- enforce_validation: {'on' if f.get('enforce_validation') else 'off'}",
        "",
        "## Checkout",
        f"- checkout HEAD: {f.get('checkout_head') or 'unknown'}",
    ]
    if f.get("checkout_head") and serving not in ("unverified", f["checkout_head"]):
        lines.append("- note: checkout and last verified build differ -- the "
                       "bot was not restarted onto the checkout build")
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
    startups = []
    log_path = Path(os.environ.get("SHITBOT_LOG", r"S:\shitbot-logs\shitbot.log"))
    if log_path.exists():
        # Startups are rare (one per process), so the scan window is much
        # wider than a login scan needs: the current startup must be in it.
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-5000:]:
            try:
                line_ts = datetime.strptime(
                    line.split(",", 1)[0], "%Y-%m-%d %H:%M:%S").astimezone().timestamp()
            except Exception:
                continue
            if "Logged in as" in line:
                login_epoch = line_ts
            m = _STARTUP_RE.search(line)
            if m:
                created = None
                if m.group(4):
                    try:
                        created = int(m.group(4))
                    except ValueError:
                        created = None
                startups.append({"ts": line_ts, "id": m.group(1),
                                 "build": m.group(2), "pid": int(m.group(3)),
                                 "created": created})
    process = _probe_process(startups[-1]["pid"]) if startups else None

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
        "startups": startups,
        "process": process,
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
