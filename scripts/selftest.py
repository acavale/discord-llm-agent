#!/usr/bin/env python3
"""Offline self-tests for the chime/debounce/presence logic (no network; _respond is stubbed).

Hermetic: builds a throwaway storage root from config.example.yaml plus a fixture member file, so it never
reads (or writes) a real deployment's data and passes on a fresh clone.

    python scripts/selftest.py
"""

from __future__ import annotations

import asyncio
import datetime
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

import discord

from discord_agent import agent as agentmod
from discord_agent.config import load_config
from discord_agent.discord_app import DiscordAgent
from discord_agent.scheduler import Scheduler
from discord_agent.store import Store


def _hermetic_env() -> None:
    """Point the loader at a fresh temp storage root seeded from the example config and a fixture member
    file. Overrides any STORAGE_ROOT in the environment so tests can never touch real data."""
    root = Path(tempfile.mkdtemp(prefix="agent-selftest-"))
    shutil.copy(_REPO / "config.example.yaml", root / "config.yaml")
    (root / "server_context.json").write_text(json.dumps({"server_name": "test", "users": [
        {"name": "Jordan", "aliases": ["jordan", "casey"], "role": "Member", "traits": [], "activities": []},
        {"name": "Taylor", "aliases": ["taylor"], "role": "Member", "traits": [], "activities": []},
    ]}), encoding="utf-8")
    os.environ["STORAGE_ROOT"] = str(root)
    os.environ["LOCAL_DATA_DIR"] = str(root / "local")
    os.environ.setdefault("DISCORD_TOKEN", "selftest-dummy")
    os.environ.setdefault("XAI_API_KEY", "selftest-dummy")


def test_smoke_artifacts(smoke):
    """Exercise the actual producer CLI entry and invoke the reporter as a subprocess."""
    import subprocess
    from unittest.mock import Mock, patch

    import smoke_markers as artifacts
    from eval_combine import combine

    def encode(row):
        return (json.dumps(row) + "\n").encode("utf-8")

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        config = root / "fixture.yaml"
        config.write_text("llm: {}\n", encoding="utf-8")
        out = root / "results"
        drafts = root / "results.drafts.jsonl"
        votes = root / "verdicts"
        votes.touch()

        def report(ok=True):
            result = subprocess.run([sys.executable, str(_REPO / "scripts/eval_combine.py"),
                                     str(out), str(drafts), str(votes)], capture_output=True, text=True)
            if not ok:
                assert result.returncode == 2, result
                return result.stderr
            assert result.returncode == 0, result.stderr
            return json.loads(result.stdout)

        assert smoke.build_sha(root) is None
        reply = {"content": "synthetic draft", "tool_calls": []}
        metadata = Mock(status_code=200)
        entries = [{"name": "fixture:latest", "digest": "a" * 64}]
        metadata.json.return_value = {"models": entries}
        args = [str(config), "--model", "fixture", "--out", str(out), "--runs", "2"]
        with (patch.object(smoke.LLM, "complete", return_value=reply),
              patch.object(smoke.requests, "get", return_value=metadata),
              patch.object(smoke, "build_sha", return_value="b" * 40),
              patch.object(smoke.time, "strftime", return_value="same-second")):
            assert smoke.main(args) == 1
            a = json.loads(out.read_bytes())
            assert a["provenance"]["model_digest"] == "a" * 64
            assert a["provenance"]["build_sha"] == "b" * 40
            assert a["provenance"]["tool_configs"] == [{"tools": [], "tool_choice": None}]
            evidence = [json.loads(line) for line in drafts.read_bytes().splitlines()]
            assert len(evidence) == 10 and all(d["run_id"] == a["run_id"] for d in evidence)
            event = next(d for d in evidence if d["fixture"] == "absent-event")
            opposite = next(d for d in evidence if d["fixture"] == "opposite")

            def vote(d, decision):
                return {**{k: d[k] for k in ("run_id", "fixture", "attempt", "sha256")}, "verdict": decision}

            original = report()
            event_trial = next(t for t in original["attempts"] if t["fixture"] == "absent-event")
            assert (event_trial["script_only_marker"], event_trial["human"]) == ("PASS", "UNREVIEWED")
            assert original["reviewed_total"] == 0
            votes.write_bytes(encode(vote(event, "fail")) + encode(vote(opposite, "pass")))
            checked = report()
            assert all(t["sha256"] == artifacts.digest_text(reply["content"]) for t in checked["attempts"])
            assert checked["script_only_counts"] == original["script_only_counts"]
            assert checked["human_counts"] == {"UNREVIEWED": 8, "PASS": 1, "FAIL": 1}
            assert checked["disagreements"] == {"marker_pass_human_fail": 1, "marker_fail_human_pass": 1}

            # Crash at the real publication boundary after drafts are synced.
            append = artifacts._append
            pending = []

            def interrupt(stream, records, tail):
                if Path(stream.name) == out:
                    pending.extend(records)
                    raise InterruptedError()
                append(stream, records, tail)

            with patch.object(artifacts, "_append", side_effect=interrupt):
                try:
                    smoke.main(args)
                except InterruptedError:
                    pass
                else:
                    raise AssertionError("interruption did not reach summary publication")
            orphan = report()
            assert orphan["attempts"] == checked["attempts"]
            assert {"error": "unmatched draft rows excluded", "count": 10} in orphan["diagnostics"]
            assert len(pending) == 1 and pending[0]["run_id"] != a["run_id"]
            partial = encode(pending[0])
            with out.open("ab") as stream:
                stream.write(partial[:len(partial) // 2])
            interrupted = report()
            assert interrupted["attempts"] == checked["attempts"]
            assert {"error": "interrupted results tail excluded"} in interrupted["diagnostics"]
            with artifacts.publisher_lock(out):
                try:
                    smoke.main(args)
                except OSError:
                    pass
                else:
                    raise AssertionError("second publisher acquired held lock")
            assert smoke.main(args) == 1
            summaries = [json.loads(line) for line in out.read_bytes().splitlines()]
            assert len(summaries) == 2
            assert summaries[0]["ts"] == summaries[1]["ts"]
            assert summaries[0]["run_id"] != summaries[1]["run_id"]
            assert len(report()["attempts"]) == 20

            entries.append({"name": "fixture:latest", "digest": "c" * 64})
            assert smoke.model_digest("http://unused/v1", "fixture") is None
            assert smoke.main(args) == 1
            unresolved = report()
            assert any(d.get("fields") == ["model_digest"] for d in unresolved["diagnostics"])

        for broken in ({**a, "runs": None}, {**a, "runs": 1},
                       {**a, "results": {"ssd-trap": a["results"]["ssd-trap"]}}):
            invalid = combine([broken], evidence, [])
            assert not invalid["attempts"] and invalid["diagnostics"]

        def legacy(row, ts):
            return {k: v for k, v in {**row, "ts": ts}.items() if k not in ("schema_version", "run_id")}

        old = legacy(a, a["ts"])
        borrowed = combine([a, old], [legacy(d, a["ts"]) for d in evidence], [vote(event, "fail")])
        assert borrowed["human_counts"] == {"UNREVIEWABLE": 10, "UNREVIEWED": 10}
        for records in (([{k: v for k, v in a.items() if k != "run_id"}], evidence, []),
                        ([a], [{k: v for k, v in event.items() if k != "run_id"}], [])):
            try:
                combine(*records)
            except ValueError as exc:
                assert "identifier" in str(exc)
            else:
                raise AssertionError("hardened row borrowed a timestamp")

        # Synthetic historical cutoff: five summaries, four sets of captured drafts.
        history, captures, decisions = [], [], []
        for n in range(5):
            ts = f"legacy-{n}"
            history.append({**legacy(a, ts), "runs": 1,
                            "results": {k: v[:1] for k, v in a["results"].items()},
                            "draft_hashes": {k: [v[0][:16]] for k, v in a["draft_hashes"].items()}})
            if n:
                for d in evidence:
                    if d["attempt"] == 1:
                        captures.append({**legacy(d, ts), "sha256": d["sha256"][:16]})
                        decision = "pass" if n <= 2 and d["fixture"] == "opposite" else "fail"
                        decisions.append(legacy(vote(d, decision), ts))
        del history[0]["draft_hashes"]
        historical = combine(history, captures, decisions)
        assert historical["human_counts"] == {"UNREVIEWABLE": 5, "PASS": 2, "FAIL": 18}
        assert historical["reviewed_total"] == 20

        with out.open("ab") as stream:
            stream.write(b'{"bad":\n' + encode(a))
        before = (out.read_bytes(), drafts.read_bytes())
        assert "invalid JSON" in report(ok=False)
        try:
            artifacts.publish(out, a, evidence)
        except ValueError as exc:
            assert "invalid JSON" in str(exc)
        else:
            raise AssertionError("publisher repaired interior corruption")
        assert before == (out.read_bytes(), drafts.read_bytes())
    print("smoke_artifacts OK")


async def test_reply_timing(client, channel_type, failing_channel):
    """Use the entry point's actual stderr handler and formatter, then parse its bytes."""
    import io
    import logging
    import time
    from contextlib import ExitStack, redirect_stderr, redirect_stdout
    from unittest.mock import AsyncMock, Mock, patch

    import requests

    from discord_agent import __main__ as app_entry
    from discord_agent import reply_timing as rt
    from discord_agent import tools
    from discord_agent.context import Entry

    def response(content, tool_calls=None):
        message = {"content": content, "tool_calls": tool_calls or []}
        fake = Mock()
        fake.json.return_value = {"choices": [{"message": message, "finish_reason": "stop"}]}
        return fake

    with tempfile.TemporaryDirectory() as temp, ExitStack() as setup:
        path = Path(temp) / "fixture.log"
        stream = setup.enter_context(path.open("w", encoding="utf-8"))
        setup.enter_context(redirect_stderr(stream))
        setup.enter_context(patch.object(logging.root, "handlers", []))
        setup.enter_context(patch.object(logging.root, "level", logging.WARNING))
        setup.enter_context(patch.object(sys, "argv", ["discord_agent", "--check"]))
        with redirect_stdout(io.StringIO()) as status:
            assert app_entry.main() == 0
        assert "discord_agent config OK" in status.getvalue()
        # Fix only the display timestamp. All operation clocks remain monotonic.
        factory = logging.getLogRecordFactory()

        def same_second(*args, **kwargs):
            record = factory(*args, **kwargs)
            record.created, record.msecs = 1_700_000_000.25, 250
            return record

        logging.setLogRecordFactory(same_second)
        setup.callback(logging.setLogRecordFactory, factory)
        setup.enter_context(patch.object(client, "banned_phrases", ["fixture phrase"]))
        setup.enter_context(patch.object(client, "debounce_secs", 0.001))
        setup.enter_context(patch.object(client, "enabled_tools", {"web_search"}))
        failing_handler = AsyncMock(side_effect=ValueError("synthetic failure"))
        # Keep the production tool schema and real dispatcher, replace just its handler.
        setup.enter_context(patch.object(tools.REGISTRY["web_search"], "handler", failing_handler))
        call = {"id": "fixture", "function": {"name": "web_search", "arguments": "{}"}}
        http = setup.enter_context(patch("discord_agent.llm.requests.post", side_effect=[
            response("", [call]), response("fixture phrase"), response("one --- two"),
            requests.Timeout("synthetic timeout"), requests.ConnectionError("synthetic failure"),
            response("send this"), response("fixture phrase"), response("fixture phrase"),
            response("chain part"), response("DONE"), response("meet at 5pm"), response("new wording"),
        ]))

        def channel(number, constructor=channel_type, bot=False):
            ch = constructor(number)
            client.transcripts.add(str(number), Entry(user="test", content="fixture input", is_bot=bot))
            return ch

        sent = channel(8101)
        # Hold the actual channel lock through worker pickup. The ready timestamp
        # precedes the wait, and multipart delivery must not move the first-send stamp.
        start = time.monotonic()
        await client._locks["8101"].acquire()
        try:
            timing = rt.ReplyTiming(start - 0.05, ready=start - 0.03)
            pending = asyncio.create_task(client._respond_now(sent, "8101", False, timing=timing))
            await asyncio.sleep(0)
            assert timing.requested is not None and timing.acquired is None
        finally:
            client._locks["8101"].release()
        await pending
        assert sent.sent == ["one", "two"]
        assert time.monotonic() - timing.sent >= 0.45

        quiet = channel(8102, bot=True)
        client._schedule_response(quiet, "8102", True, False, received=time.monotonic())
        await client._pending["8102"]["task"]
        assert not quiet.sent and http.call_count == 3
        for num, constructor in ((8103, channel_type), (8104, channel_type),
                                 (8105, failing_channel), (8106, channel_type)):
            ch = channel(num, constructor)
            await client._respond_now(ch, str(num), False)
            assert not ch.sent
        with patch.object(client, "chain_enabled", True), patch.object(client, "chain_max", 2):
            ch = channel(8107)
            await client._respond_now(ch, "8107", False)
            assert ch.sent == ["chain part"]
        with patch.object(client, "validation_enforced", True):
            ch = channel(8108)
            await client._respond_now(ch, "8108", False)
            assert ch.sent == ["new wording"]
        locked = channel(8109)
        async with client._locks["8109"]:
            waiting = asyncio.create_task(client._respond_now(locked, "8109", False))
            await asyncio.sleep(0)
            waiting.cancel()
            try:
                await waiting
            except asyncio.CancelledError:
                pass
            else:
                raise AssertionError("cancellation was swallowed")
        assert http.call_count == 12
        stream.flush()
        lines = path.read_text(encoding="utf-8").splitlines()
        framed = [line for line in lines if rt.parse_line(line) is not None]
        turns = [rt.parse_line(line) for line in framed]
        assert [t["outcome"] for t in turns] == ["sent", "quiet", "timeout", "failed", "failed", "no_send", "sent", "sent", "cancelled"]
        assert len({t["turn"] for t in turns}) == len(turns)
        assert len({line[:19] for line in framed}) == 1
        assert sum("reply latency:" in line for line in lines) == 2
        one, two = turns[:2]
        assert one["received_to_ready_ms"] == 20 and one["ready_to_lock_request_ms"] >= 30
        assert one["lock_wait_ms"] == rt.ms(timing.requested, timing.acquired)
        assert one["decision_to_first_send_ms"] == rt.ms(timing.decision, timing.sent)
        assert two["received_to_ready_ms"] is not None and two["ready_to_lock_request_ms"] is None
        assert two["attempts"] == [] and two["lock_wait_ms"] is None
        for t in turns[1:6]:
            assert t["decision_to_first_send_ms"] is None
        first, retry = one["attempts"]
        assert [a["reason"] for a in one["attempts"]] == ["initial", "ban_retry"]
        assert first["outcome"] == "retried" and retry["outcome"] == "sent"
        assert first["tool"][0]["outcome"] == "failed" and first["tool"][0]["name"] == "web_search"
        assert first["tool_union_ms"] is not None
        assert abs(first["non_tool_ms"] + first["tool_union_ms"] - first["draft_complete_ms"]) <= 0.002
        assert first["validation_ms"] is None and retry["validation_ms"] is not None
        assert turns[2]["attempts"][0]["provider"][0]["outcome"] == "timeout"
        assert turns[3]["attempts"][0]["provider"][0]["outcome"] == "failed"
        assert turns[4]["send_errors"] == 1
        assert turns[5]["attempts"][-1]["outcome"] == "suppressed"
        assert turns[6]["attempts"][-1]["reason"] == "chain_decision"
        regen = turns[7]["attempts"]
        assert [(a["reason"], a["outcome"]) for a in regen] == [("initial", "retried"), ("validation_retry", "sent")]
        assert all(a["validation_ms"] is not None for a in regen)
        assert turns[8]["attempts"] == [] and turns[8]["lock_wait_ms"] is None
        for t in turns:
            for a in t["attempts"]:
                tag = f" reply_turn={t['turn']} attempt={a['n']}"
                assert sum(tag in line for line in lines) == len(a["provider"])
        assert "fixture input" not in "".join(framed) and "fixture phrase" not in "".join(framed)

    # Overlap, nesting and gaps: union = [1,5]+[7,8], never sum or envelope.
    attempt = rt.Attempt("test", 1, "initial", start=0, end=10, completed=True)
    attempt.tool = [rt.Span(a, (b, "ok")) for a, b in [(2, 4), (1, 3), (3, 5), (7, 8)]]
    measured = attempt.report(0)
    assert measured["tool_union_ms"] == measured["non_tool_ms"] == 5000
    print("reply_timing formatter, joins, segments, retries and terminal outcomes OK")


async def main() -> int:
    _hermetic_env()
    cfg = load_config()
    st = Store(cfg)
    intents = discord.Intents.default()
    intents.message_content = True
    intents.members = True
    intents.presences = True
    c = DiscordAgent(cfg, st, intents=intents)

    # name-drop detection
    assert c._is_name_drop("man agent is dumb")
    assert c._is_name_drop("shut up bot")
    assert not c._is_name_drop("just playing fortnite")
    print("name_drop_detect OK")

    # debounce coalescing: a burst becomes ONE reply; directed (allow_silence=False) wins
    calls = []

    async def fake_respond(channel, cid, allow_silence=False, consume_budget=False, **kwargs):
        calls.append((cid, allow_silence, consume_budget))

    c._respond = fake_respond
    c.debounce_secs = 0.3

    class Ch:
        id = 999

    ch = Ch()
    c._schedule_response(ch, "999", allow_silence=True, consume_budget=True)
    await asyncio.sleep(0.1)
    c._schedule_response(ch, "999", allow_silence=True, consume_budget=True)
    await asyncio.sleep(0.1)
    c._schedule_response(ch, "999", allow_silence=False, consume_budget=False)
    await asyncio.sleep(0.6)
    assert len(calls) == 1, f"expected 1 coalesced reply, got {len(calls)}: {calls}"
    assert calls[0][1] is False, "directed trigger should force allow_silence=False"
    print("debounce_coalesce OK", calls)

    # presence: identity groups built from server_context, with alias bridge
    groups = c._identity_groups()
    assert any("jordan" in g and "casey" in g for g in groups), "alias group missing"
    print("identity_groups OK")

    # scheduler matches case-insensitively (schedule 'Jordan' vs online token 'jordan')
    tmp = Path(tempfile.mkdtemp()) / "sched.json"
    tmp.write_text(json.dumps({"schedules": [{
        "id": "t", "type": "condition_based", "enabled": True, "channel_id": "1",
        "conditions": {"users_online": ["Jordan"]}, "cooldown_hours": 1,
    }]}))
    def rec(key, names, acts=(), platforms=("desktop",), display=None):
        return {"key": key, "display": display or key, "names": {n.lower() for n in names},
                "status": "online", "platforms": list(platforms),
                "activities": [{"type": t, "name": n} for (t, n) in acts]}

    fired = []

    async def on_intent(s, match=None):
        fired.append((s["id"], (match or {}).get("activity_name", "")))

    sc = Scheduler(tmp, on_intent=on_intent, is_channel_busy=lambda _c: False)
    sc._primed = True  # simulate a live (post-startup) state so the first tick is treated as a transition
    await sc.on_presence([rec("100", ["jordan"])])  # legacy conditions schedule, came-online trigger
    assert [f[0] for f in fired] == ["t"], f"legacy presence match failed: {fired}"
    print("presence_lowercase_match OK")

    # rich-presence: fire only when a matching activity STARTS, with type + name filters; not on stop/refire
    tmp2 = Path(tempfile.mkdtemp()) / "sched2.json"
    tmp2.write_text(json.dumps({"schedules": [{
        "id": "ftn", "type": "condition_based", "enabled": True, "channel_id": "1", "cooldown_hours": 1,
        "presence": {"users_online": [], "trigger_on_new_activity": True, "filters": {
            "activity_type": {"enabled": True, "value": "playing"},
            "activity_name_contains": {"enabled": True, "value": "fortnite"},
            "platform": {"enabled": False, "value": None}}},
    }]}))
    fired2 = []

    async def on_intent2(s, match=None):
        fired2.append((s["id"], (match or {}).get("activity_name", "")))

    sc2 = Scheduler(tmp2, on_intent=on_intent2, is_channel_busy=lambda _c: False)
    sc2._primed = True
    await sc2.on_presence([rec("200", ["taylor"], acts=[("listening", "A$AP - x")])])      # online, no fortnite
    assert fired2 == [], f"should not fire without fortnite: {fired2}"
    await sc2.on_presence([rec("200", ["taylor"], acts=[("listening", "A$AP - x"), ("playing", "Fortnite")])])
    assert [f[0] for f in fired2] == ["ftn"] and fired2[0][1] == "Fortnite", f"fortnite start: {fired2}"
    await sc2.on_presence([rec("200", ["taylor"], acts=[("playing", "Fortnite")])])        # no new act + cooldown
    assert [f[0] for f in fired2] == ["ftn"], f"should not refire: {fired2}"
    print("presence_activity_trigger OK")

    # broad greeting (trigger_on_new_activity + no filters) fires on ANY change kind; a filtered schedule
    # stays activity-specific. Checked via _match_user directly to sidestep the 1h cooldown floor.
    pcfg_broad = {"users": {"taylor"}, "new_activity": True, "activity_type": None,
                  "name_contains": None, "platform": None}
    cur_b = {"200": rec("200", ["taylor"], acts=[("playing", "Fortnite")])}
    assert sc2._match_user(pcfg_broad, cur_b, {"200": {"came_online": False,
        "new_acts": {("playing", "Fortnite")}, "new_platforms": set()}}), "broad: activity start should fire"
    assert sc2._match_user(pcfg_broad, cur_b, {"200": {"came_online": True,
        "new_acts": set(), "new_platforms": set()}}), "broad: came-online should fire"
    assert sc2._match_user(pcfg_broad, cur_b, {"200": {"came_online": False,
        "new_acts": set(), "new_platforms": set()}}) is None, "broad: no change should not fire"
    pcfg_ftn = {"users": set(), "new_activity": True, "activity_type": "playing",
                "name_contains": "fortnite", "platform": None}
    assert sc2._match_user(pcfg_ftn, cur_b, {"200": {"came_online": True,
        "new_acts": set(), "new_platforms": set()}}) is None, "filtered: came-online alone must not fire"
    print("presence_broad_and_filtered OK")

    roster = DiscordAgent._presence_roster_text([
        rec("1", ["casey"], acts=[("playing", "Fortnite")], display="casey"),
        rec("2", ["taylor"], acts=[("playing", "Fortnite")], display="taylor"),
        rec("3", ["karl"], acts=[("listening", "A$AP Mob - x")], display="karl"),
        rec("4", ["morgan"], acts=[], display="morgan"),
    ])
    assert "Fortnite: casey, taylor" in roster, roster
    assert "listening to A$AP Mob - x: karl" in roster, roster
    assert "nothing showing: morgan" in roster, roster
    print("presence_roster_text OK")

    # ONE post per user per window, whatever the trigger. A plain come-on greets at most once per the (long)
    # per-user cooldown, and a real activity start/switch NO LONGER bypasses that window (it used to fire
    # unconditionally, so anyone launching/switching games got greeted repeatedly). A stop fires nothing;
    # music starts and song-to-song churn don't fire. After the window expires, the user is eligible again.
    tmp3 = Path(tempfile.mkdtemp()) / "sched3.json"
    tmp3.write_text(json.dumps({"schedules": [{
        "id": "mon", "type": "condition_based", "enabled": True, "channel_id": "1",
        "presence": {"users_online": [], "trigger_on_new_activity": True, "per_user_cooldown": True,
                     "per_user_cooldown_minutes": 1440, "filters": {
                         "activity_type": {"enabled": False, "value": None},
                         "activity_name_contains": {"enabled": False, "value": None},
                         "platform": {"enabled": False, "value": None}}},
    }]}))
    fired3 = []

    async def on_intent3(s, match=None):
        fired3.append(((match or {}).get("user", ""), (match or {}).get("activity_name", "")))

    sc3 = Scheduler(tmp3, on_intent=on_intent3, is_channel_busy=lambda _c: False)
    sc3._primed = True
    await sc3.on_presence([rec("10", ["casey"], display="casey")])               # online idle -> greeted
    assert fired3 == [("casey", "")], fired3
    await sc3.on_presence([])                                                         # dips offline
    await sc3.on_presence([rec("10", ["casey"], display="casey")])               # back idle, in window
    assert fired3 == [("casey", "")], f"repeat come-on within window should not re-greet: {fired3}"
    await sc3.on_presence([rec("10", ["casey"], acts=[("playing", "Fortnite")], display="casey")])
    assert len(fired3) == 1, f"game start must NOT re-post inside the per-user window: {fired3}"
    await sc3.on_presence([rec("10", ["casey"], acts=[("playing", "Marvel Rivals")], display="casey")])
    assert len(fired3) == 1, f"game switch must NOT re-post inside the window: {fired3}"
    await sc3.on_presence([rec("10", ["casey"], acts=[("playing", "Marvel Rivals"),
                           ("listening", "A$AP - x")], display="casey")])           # music start (not real)
    assert len(fired3) == 1, f"music start should not fire: {fired3}"
    await sc3.on_presence([rec("10", ["casey"], acts=[("playing", "Marvel Rivals"),
                           ("listening", "A$AP - y")], display="casey")])           # song-to-song churn
    assert len(fired3) == 1, f"song churn should not fire: {fired3}"
    await sc3.on_presence([rec("10", ["casey"], display="casey")])               # game -> idle (a stop)
    assert len(fired3) == 1, f"a stop should not fire: {fired3}"
    # window expires -> eligible again (backdate the flag past the 1440-minute window)
    sc3._user_fired[("mon", "10")] = datetime.datetime.now() - datetime.timedelta(hours=25)
    await sc3.on_presence([rec("10", ["casey"], acts=[("playing", "Fortnite")], display="casey")])
    assert len(fired3) == 2 and fired3[-1] == ("casey", "Fortnite"), f"should fire after window: {fired3}"
    print("presence_one_post_per_window OK")

    # greeting probability: a plain come-on is greeted only on a winning roll (an activity start is not
    # probability-gated). A losing roll stamps nothing, so the user re-rolls on the next pop-on. Once ANY
    # post lands for a user -- greeting or activity -- the per-user window blocks further posts regardless of
    # rolls, until it expires. RNG is patched for determinism.
    import discord_agent.scheduler as schedmod
    tmpP = Path(tempfile.mkdtemp()) / "schedP.json"
    tmpP.write_text(json.dumps({"schedules": [{
        "id": "mon", "type": "condition_based", "enabled": True, "channel_id": "1",
        "presence": {"users_online": [], "trigger_on_new_activity": True, "per_user_cooldown": True,
                     "per_user_cooldown_minutes": 1440, "filters": {
                         "activity_type": {"enabled": False, "value": None},
                         "activity_name_contains": {"enabled": False, "value": None},
                         "platform": {"enabled": False, "value": None}}},
    }]}))
    firedP = []

    async def on_intentP(s, match=None):
        firedP.append(((match or {}).get("user", ""), (match or {}).get("activity_name", "")))

    scP = Scheduler(tmpP, on_intent=on_intentP, is_channel_busy=lambda _c: False, greet_probability=0.75)
    scP._primed = True
    _orig_rand = schedmod.random.random
    try:
        schedmod.random.random = lambda: 0.9                                   # losing roll (0.9 >= 0.75)
        await scP.on_presence([rec("70", ["z"], display="z")])
        await scP.on_presence([])
        await scP.on_presence([rec("70", ["z"], display="z")])
        assert firedP == [], f"losing rolls should not greet (and not stamp): {firedP}"
        await scP.on_presence([rec("70", ["z"], acts=[("playing", "Fortnite")], display="z")])
        assert firedP == [("z", "Fortnite")], f"activity fires even on a losing roll (never stamped): {firedP}"
        await scP.on_presence([])                                              # z offline (drops the game)
        schedmod.random.random = lambda: 0.1                                   # winning roll (0.1 < 0.75)
        await scP.on_presence([rec("70", ["z"], display="z")])
        assert len(firedP) == 1, f"the activity post stamped z, so no greeting inside the window: {firedP}"
        # expire the window -> a winning roll greets again
        scP._user_fired[("mon", "70")] = datetime.datetime.now() - datetime.timedelta(hours=25)
        await scP.on_presence([])
        await scP.on_presence([rec("70", ["z"], display="z")])
        assert len(firedP) == 2 and firedP[1] == ("z", ""), f"winning roll after window should greet: {firedP}"
    finally:
        schedmod.random.random = _orig_rand
    print("presence_greet_probability OK")

    # startup priming: the FIRST on_presence tick after boot records the baseline (everyone already online
    # or mid-activity) WITHOUT firing, so a restart no longer spams the channel. A later real transition fires.
    tmp4 = Path(tempfile.mkdtemp()) / "sched4.json"
    tmp4.write_text(json.dumps({"schedules": [{
        "id": "mon", "type": "condition_based", "enabled": True, "channel_id": "1",
        "presence": {"users_online": [], "trigger_on_new_activity": True, "per_user_cooldown": True,
                     "per_user_cooldown_minutes": 60, "filters": {
                         "activity_type": {"enabled": False, "value": None},
                         "activity_name_contains": {"enabled": False, "value": None},
                         "platform": {"enabled": False, "value": None}}},
    }]}))
    fired4 = []

    async def on_intent4(s, match=None):
        fired4.append((match or {}).get("user", ""))

    sc4 = Scheduler(tmp4, on_intent=on_intent4, is_channel_busy=lambda _c: False)  # _primed defaults False
    await sc4.on_presence([rec("10", ["casey"], display="casey")])             # boot: online -> prime only
    assert fired4 == [], f"startup tick must prime silently, not fire: {fired4}"
    await sc4.on_presence([rec("10", ["casey"], acts=[("playing", "Fortnite")], display="casey")])
    assert fired4 == ["casey"], f"post-startup transition should fire: {fired4}"
    print("presence_startup_priming OK")

    # noise filtering: custom-status edits and bare platform switches must NOT wake the monitor; only coming
    # online or a real activity start does.
    tmp6 = Path(tempfile.mkdtemp()) / "sched6.json"
    tmp6.write_text(json.dumps({"schedules": [{
        "id": "mon", "type": "condition_based", "enabled": True, "channel_id": "1",
        "presence": {"users_online": [], "trigger_on_new_activity": True, "per_user_cooldown": True,
                     "per_user_cooldown_minutes": 1, "filters": {
                         "activity_type": {"enabled": False, "value": None},
                         "activity_name_contains": {"enabled": False, "value": None},
                         "platform": {"enabled": False, "value": None}}},
    }]}))
    fired6 = []

    async def on_intent6(s, match=None):
        fired6.append((match or {}).get("user", ""))

    sc6 = Scheduler(tmp6, on_intent=on_intent6, is_channel_busy=lambda _c: False)  # _primed defaults False
    await sc6.on_presence([rec("10", ["b"], acts=[("custom", "vibing")], platforms=("desktop",), display="b")])
    assert fired6 == [], f"startup primes: {fired6}"
    await sc6.on_presence([rec("10", ["b"], acts=[("custom", "grinding")], platforms=("desktop",), display="b")])
    assert fired6 == [], f"custom-status edit must not fire: {fired6}"
    await sc6.on_presence([rec("10", ["b"], acts=[("custom", "grinding")], platforms=("mobile",), display="b")])
    assert fired6 == [], f"platform flip must not fire: {fired6}"
    await sc6.on_presence([rec("10", ["b"], acts=[("custom", "grinding"), ("playing", "Fortnite")],
                           platforms=("mobile",), display="b")])
    assert fired6 == ["b"], f"real activity start should fire: {fired6}"
    print("presence_noise_filtered OK")

    # presence event line: anchors a fired post on the SPECIFIC change, not a generic room summary
    ev_game = DiscordAgent._presence_event_line({"user": "taylor", "activity_name": "Fortnite", "activity_type": "playing"})
    assert "taylor" in ev_game and "Fortnite" in ev_game and "playing" in ev_game and "specifically" in ev_game, ev_game
    ev_online = DiscordAgent._presence_event_line({"user": "karl", "activity_name": "", "activity_type": ""})
    assert "karl" in ev_online and "came online" in ev_online and "room" in ev_online, ev_online
    ev_status = DiscordAgent._presence_event_line({"user": "morgan", "activity_name": "grinding", "activity_type": "custom"})
    assert "morgan" in ev_status and "came online" in ev_status and "grinding" in ev_status, ev_status
    print("presence_event_line OK")

    # send-chain step 1: the follow-up decision. Continues ONLY on an explicit keep_going; defaults to stop
    # on a plain answer, and short-circuits to stop at the cap WITHOUT asking the model.
    class _FakeLLM:
        def __init__(self, resp):
            self._resp = resp

        def complete(self, *a, **k):
            return self._resp

    keep = _FakeLLM({"content": "", "tool_calls": [{"id": "1", "name": "keep_going", "arguments": {}}]})
    stop = _FakeLLM({"content": "DONE", "tool_calls": []})
    assert await agentmod.decide_followup(keep, "sys", [{"role": "user", "content": "hi"}], 1, 3) is True
    assert await agentmod.decide_followup(stop, "sys", [{"role": "user", "content": "hi"}], 1, 3) is False
    assert await agentmod.decide_followup(keep, "sys", [], 3, 3) is False  # at cap: stop without asking
    print("followup_decision OK")

    # send-chain step 2: the _emit_chain loop. One message per turn; context rebuilt from the live transcript
    # between turns; continues on decide_followup up to the hard cap. Agent + decision are stubbed.
    class _NullCtx:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *a):
            return False

    class _FakeChannel:
        def __init__(self, cid):
            self.sent = []
            self.id = cid
            self.guild = None  # skip the archive path (no disk writes in the test)

        def typing(self):
            return _NullCtx()

        async def send(self, text):
            self.sent.append(text)

    _orig_run, _orig_decide = agentmod.run, agentmod.decide_followup
    _saved_style = c.style_samples
    c.style_samples = 0  # skip the recent_chatter DB hit during follow-up context rebuilds
    try:
        # (a) continue once then stop: two messages, in order; returns the last one
        seq_a = ["hey alex hows it going", "you been on fortnite lately?"]
        dec_a = [True, False]
        st_a = {"r": 0, "d": 0}

        async def _run_a(*a, **k):
            i = st_a["r"]
            st_a["r"] += 1
            return agentmod.AgentResult(text=seq_a[i] if i < len(seq_a) else None)

        async def _dec_a(*a, **k):
            i = st_a["d"]
            st_a["d"] += 1
            return dec_a[i] if i < len(dec_a) else False

        agentmod.run, agentmod.decide_followup = _run_a, _dec_a
        ch_a = _FakeChannel(4242)
        last = await c._emit_chain(ch_a, str(ch_a.id), "sys", [{"role": "user", "content": "yo"}],
                                   allow_silence=False, consume_budget=False, max_chain=3)
        assert ch_a.sent == seq_a, ch_a.sent
        assert last == seq_a[-1], last

        # (b) hard cap stops the chain even when the model always wants to continue
        seq_b = ["m1", "m2", "m3", "m4"]
        st_b = {"r": 0}

        async def _run_b(*a, **k):
            i = st_b["r"]
            st_b["r"] += 1
            return agentmod.AgentResult(text=seq_b[i] if i < len(seq_b) else None)

        async def _always(*a, **k):
            return True

        agentmod.run, agentmod.decide_followup = _run_b, _always
        ch_b = _FakeChannel(4243)
        await c._emit_chain(ch_b, str(ch_b.id), "sys", [{"role": "user", "content": "yo"}], max_chain=2)
        assert ch_b.sent == ["m1", "m2"], ch_b.sent

        # (c) a human speaking mid-chain (cancel event set) ends the chain after the current message
        st_c = {"r": 0}
        ch_c = _FakeChannel(4244)

        async def _run_c(*a, **k):
            st_c["r"] += 1
            ev = c._chain_cancel.get(str(ch_c.id))  # simulate on_message firing right after the first send
            if ev is not None:
                ev.set()
            return agentmod.AgentResult(text=f"msg{st_c['r']}")

        agentmod.run, agentmod.decide_followup = _run_c, _always
        await c._emit_chain(ch_c, str(ch_c.id), "sys", [{"role": "user", "content": "yo"}], max_chain=3)
        assert ch_c.sent == ["msg1"], ch_c.sent
    finally:
        agentmod.run, agentmod.decide_followup = _orig_run, _orig_decide
        c.style_samples = _saved_style
    print("emit_chain OK")

    # reply latency: the receipt time is a _respond local passed only to that turn's own send.
    # A turn that stays quiet leaves nothing behind, so a later scheduled-style send in the same
    # channel logs no sample; a real reply logs exactly one, bucketed by the turn's tools; a
    # failed send never fires the callback. Regression for the shared-stamp leak.
    import logging as _logging

    from discord_agent.context import Entry as _LatEntry

    class _LatChannel:
        def __init__(self, cid):
            self.sent = []
            self.id = cid
            self.guild = None

        def typing(self):
            return _NullCtx()

        async def send(self, text):
            self.sent.append(text)

    class _FlakyChannel(_LatChannel):
        def __init__(self, cid):
            super().__init__(cid)
            self.fail_next = True

        async def send(self, text):
            if self.fail_next:
                self.fail_next = False
                raise discord.DiscordException("boom")
            self.sent.append(text)

    _lat_records = []

    class _LatHandler(_logging.Handler):
        def emit(self, record):
            _lat_records.append(record.getMessage())

    _lat_logger = _logging.getLogger("discord_agent.discord_app")
    _lat_handler = _LatHandler()
    _lat_logger.addHandler(_lat_handler)
    _lat_prev_level = _lat_logger.level
    _lat_logger.setLevel(_logging.INFO)
    _orig_run_lat = agentmod.run
    _saved_fake = c.__dict__.pop("_respond", None)  # the debounce section leaves a fake on the instance
    _saved_chain, _saved_weights = c.chain_enabled, c.msg_count_weights
    _saved_reflect = c._maybe_reflect
    c.chain_enabled = False
    c.msg_count_weights = [0, 0, 1]  # replies always split to the full part count
    c._maybe_reflect = lambda cid: None
    c.style_samples = 0
    c.__dict__.pop("_respond", None)  # the debounce test stubbed it on the instance; this block needs the real one
    try:
        def _lat_lines():
            return [m for m in _lat_records if m.startswith("reply latency:")]

        # (a) quiet turn, then a scheduled-style send in the same channel: delivered, no sample
        ch_q = _LatChannel(777001)

        async def _run_quiet(*a, **k):
            return agentmod.AgentResult(text=None)

        agentmod.run = _run_quiet
        c.transcripts.add("777001", _LatEntry(user="sam", content="hello there"))
        await c._respond(ch_q, "777001", allow_silence=True)
        assert ch_q.sent == [], ch_q.sent
        await c._send_multi(ch_q, "scheduled post text")
        assert ch_q.sent == ["scheduled post text"], ch_q.sent
        assert _lat_lines() == [], _lat_lines()

        # (b) a plain reply: exactly one sample, bucket no_search, both parts sent
        ch_p = _LatChannel(777002)

        async def _run_plain(*a, **k):
            return agentmod.AgentResult(text="one\n---\ntwo", tools=())

        agentmod.run = _run_plain
        c.transcripts.add("777002", _LatEntry(user="sam", content="hello there"))
        await c._respond(ch_p, "777002", allow_silence=False)
        assert ch_p.sent == ["one", "two"], ch_p.sent
        _lines = _lat_lines()
        assert len(_lines) == 1 and "bucket=no_search" in _lines[0], _lines

        # (c) a search reply: one more sample, bucket search
        ch_s = _LatChannel(777003)

        async def _run_search(*a, **k):
            return agentmod.AgentResult(text="found it", tools=("web_search",))

        agentmod.run = _run_search
        c.transcripts.add("777003", _LatEntry(user="sam", content="look this up"))
        await c._respond(ch_s, "777003", allow_silence=False)
        _lines = _lat_lines()
        assert len(_lines) == 2 and "bucket=search" in _lines[1], _lines

        # (d) failed send: the callback fires only on a successful send, exactly once
        ch_f = _FlakyChannel(777004)
        _fires = []
        await c._send_multi(ch_f, "retry me", on_first_send=lambda: _fires.append(1))
        assert ch_f.sent == [] and _fires == [], (ch_f.sent, _fires)
        await c._send_multi(ch_f, "retry me", on_first_send=lambda: _fires.append(1))
        assert ch_f.sent == ["retry me"] and _fires == [1], (ch_f.sent, _fires)

        agentmod.run = _orig_run_lat
        await test_reply_timing(c, _LatChannel, _FlakyChannel)
    finally:
        agentmod.run = _orig_run_lat
        if _saved_fake is not None:
            c._respond = _saved_fake
        c.chain_enabled, c.msg_count_weights = _saved_chain, _saved_weights
        c._maybe_reflect = _saved_reflect
        c.style_samples = _saved_style
        _lat_logger.removeHandler(_lat_handler)
        _lat_logger.setLevel(_lat_prev_level)
    print("reply_latency OK")

    # message-count weighting: weights load (3, positive); the cap merges any excess into the last message
    assert len(c.msg_count_weights) == 3 and sum(c.msg_count_weights) > 0, c.msg_count_weights
    assert c._split_into_messages("a\n---\nb\n---\nc", cap=1) == ["a\n\nb\n\nc"]
    assert c._split_into_messages("a\n---\nb\n---\nc", cap=2) == ["a", "b\n\nc"]
    assert c._split_into_messages("a\n---\nb\n---\nc", cap=3) == ["a", "b", "c"]
    assert "SINGLE" in c._msg_count_directive(1) and "EXACTLY 3" in c._msg_count_directive(3)
    print("message_count_weighting OK")

    # member memory dedupe: an exact restatement or a redundant substring is NOT re-appended; a genuinely
    # new fact is; an unknown name creates a member. Guards against bloat once reflection writes regularly.
    from discord_agent.memory import MemberMemory
    mm_path = Path(tempfile.mkdtemp()) / "server_context.json"
    mm_path.write_text(json.dumps({"server_name": "t", "users": [
        {"name": "Taylor", "aliases": ["taylor"], "role": "Member", "traits": ["plays Terraria"], "activities": []}
    ]}))
    mm = MemberMemory(mm_path)
    assert mm.note("taylor", "plays Terraria").startswith("("), "exact dup should be skipped"
    assert mm.note("Taylor", "Terraria").startswith("("), "substring of an existing trait should be skipped"
    assert mm.note("taylor", "into chess").startswith("Noted"), "a new fact should be recorded"
    assert mm.data["users"][0]["traits"] == ["plays Terraria", "into chess"], mm.data["users"][0]["traits"]
    assert mm.note("Karl", "shares music").startswith("Added"), "a new member should be created"
    print("member_note_dedupe OK")

    # reflection: strict-JSON extraction from a stubbed LLM, then apply through the deduping note. Fenced
    # output is tolerated; junk/empty/malformed output yields no facts and never raises.
    from discord_agent import reflection as reflectmod

    class _JsonLLM:
        def __init__(self, content):
            self._c = content

        def complete(self, *a, **k):
            return {"content": self._c, "tool_calls": []}

    good = _JsonLLM('{"facts": [{"name": "taylor", "fact": "codes in C"}, '
                    '{"name": "taylor", "fact": "into chess"}]}')  # 2nd already known -> deduped on apply
    facts = reflectmod.extract_member_facts(good, "taylor: been writing C all day", "known: into chess", ["taylor"])
    assert [f["fact"] for f in facts] == ["codes in C", "into chess"], facts
    applied = reflectmod.apply_facts(mm, facts)
    assert applied == ["Noted about Taylor: codes in C"], applied  # the known one was skipped by note()
    fenced = _JsonLLM('```json\n{"facts": [{"name": "karl", "fact": "makes playlists"}]}\n```')
    assert reflectmod.extract_member_facts(fenced, "karl: heres a playlist", "", ["karl"])[0]["fact"] == "makes playlists"
    assert reflectmod.extract_member_facts(_JsonLLM("i cannot help"), "x: hi", "", ["x"]) == []
    assert reflectmod.extract_member_facts(_JsonLLM(""), "x: hi", "", ["x"]) == []
    assert reflectmod.extract_member_facts(_JsonLLM('{"facts": "nope"}'), "x: hi", "", ["x"]) == []
    assert reflectmod.extract_member_facts(_JsonLLM('{"facts": []}'), "", "", ["x"]) == []  # empty evidence
    print("reflection_extract_apply OK")

    # owner !reflect command wiring: seed a human line, stub the reflection pass, assert it reports back.
    from discord_agent.context import Entry as _Entry
    _rc_replies = []

    class _NullCtx2:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *a):
            return False

    class _ReflectChan:
        def __init__(self, cid):
            self.id = cid
            self.name = "chat"

        def typing(self):
            return _NullCtx2()

    class _ReflectMsg:
        def __init__(self, cid):
            self.channel = _ReflectChan(cid)

        async def reply(self, text):
            _rc_replies.append(text)

    c.transcripts.add("88", _Entry(user="karl", content="new soundcloud drop tonight"))
    _orig_rac = c._reflect_after_chain

    async def _fake_rac(cid):
        return ["Noted about Karl: shares SoundCloud drops"]

    c._reflect_after_chain = _fake_rac
    try:
        await c._cmd_reflect(_ReflectMsg("88"))
        assert _rc_replies and _rc_replies[0].startswith("recorded:") and "SoundCloud" in _rc_replies[0], _rc_replies
    finally:
        c._reflect_after_chain = _orig_rac
    print("reflect_command OK")

    # quirks surface the most RECENT, not the oldest (uses is never incremented, so ranking by it would
    # bury newly-formed quirks). Add >12 and assert the newest show and the oldest are dropped.
    from discord_agent.memory import Quirks
    q = Quirks(Path(tempfile.mkdtemp()) / "quirks.json", max_quirks=24)
    for i in range(14):
        q.data["quirks"].append({"text": f"quirk{i}", "created": 1000 + i, "uses": 0})
    shown = {ln[2:] for ln in q.format_for_prompt().splitlines() if ln.startswith("- ")}
    assert "quirk13" in shown and "quirk2" in shown, shown          # newest 12 shown
    assert "quirk0" not in shown and "quirk1" not in shown, shown   # oldest two buried
    print("quirks_recency OK")

    # provider switch: LLM builds the right endpoint URL per provider and merges provider-specific payload
    # extras (Ollama keep_alive) without polluting the Grok path.
    from discord_agent.llm import LLM as _LLM
    _g = _LLM(api_key="x", model="grok-4.20-0309-reasoning")
    assert _g.url == "https://api.x.ai/v1/chat/completions", _g.url
    assert _g.extra_payload == {}, _g.extra_payload
    _o = _LLM(api_key="ollama", model="qwen3:30b-a3b-instruct-2507-q8_0",
              base_url="http://localhost:11434/v1", extra_payload={"keep_alive": -1})
    assert _o.url == "http://localhost:11434/v1/chat/completions", _o.url
    assert _o.extra_payload == {"keep_alive": -1}, _o.extra_payload
    print("llm_provider_switch OK")

    # tool-call recovery: a local model that emits a Hermes <tool_call> block (or a bare JSON tool object)
    # as TEXT gets it recovered into a structured call AND stripped from the content, so the tool runs and
    # the raw call never leaks into a channel. This is the fix for the Qwen3-via-Ollama leak.
    from discord_agent.llm import _recover_tool_calls_from_text as _rtc
    _tc, _clean = _rtc('sup gamers\n<tool_call>\n{"name": "web_search", "arguments": {"query": "fortnite update"}}\n</tool_call>')
    assert len(_tc) == 1 and _tc[0]["name"] == "web_search" and _tc[0]["arguments"]["query"] == "fortnite update", _tc
    assert "<tool_call>" not in _clean and "web_search" not in _clean, repr(_clean)
    _tc2, _clean2 = _rtc('{"name": "recall", "arguments": {"query": "lebron"}}')
    assert _tc2 and _tc2[0]["name"] == "recall" and _clean2 == "", (_tc2, _clean2)
    _tc3, _clean3 = _rtc("just a normal banter message with no tools")
    assert _tc3 == [] and _clean3 == "just a normal banter message with no tools", (_tc3, _clean3)
    # positional narration of a known tool (the DM leak form) is stripped whole-line, keeping real text
    _tc4, _clean4 = _rtc('huh weird\nremember_member("alex", "likes glitch spirits")', frozenset({"remember_member"}))
    assert _tc4 == [] and "remember_member(" not in _clean4 and _clean4.strip() == "huh weird", (_tc4, _clean4)
    print("toolcall_recovery OK")

    # search-spiral backstop: web_search is dropped from the toolset after _SEARCH_CAP calls so the loop
    # can't chain endless failing searches. Fake LLM searches whenever it's allowed; assert it stops at cap.
    from discord_agent import agent as _agentmod
    from discord_agent.agent import _SEARCH_CAP

    class _SearchLLM:
        def complete(self, messages, tools=None, temperature=None, tool_choice="auto", timeout=None):
            names = {t.get("function", {}).get("name") for t in (tools or [])}
            if "web_search" in names:
                return {"content": "", "tool_calls": [{"id": "", "name": "web_search", "arguments": {"query": "x"}}]}
            return {"content": "done searching", "tool_calls": []}

    _dispatch_calls = []
    _orig_dispatch = _agentmod.toolreg.dispatch

    async def _fake_dispatch(name, args, ctx):
        _dispatch_calls.append(name)
        return "no results"

    _agentmod.toolreg.dispatch = _fake_dispatch
    try:
        _res = await _agentmod.run(_SearchLLM(), "sys", [{"role": "user", "content": "hi"}],
                                   {"web_search"}, None, allow_silence=False, max_rounds=6)
    finally:
        _agentmod.toolreg.dispatch = _orig_dispatch
    assert _dispatch_calls.count("web_search") == _SEARCH_CAP, _dispatch_calls
    assert _res.text == "done searching", _res.text
    print("search_cap OK")

    # recall cap: same backstop shape as search. A model that recalls whenever allowed gets one
    # archive look per turn, then recall leaves the toolset and it must answer.
    from discord_agent.agent import _RECALL_CAP

    class _RecallLLM:
        def complete(self, messages, tools=None, temperature=None, tool_choice="auto", timeout=None):
            names = {t.get("function", {}).get("name") for t in (tools or [])}
            if "recall" in names:
                return {"content": "", "tool_calls": [{"id": "", "name": "recall", "arguments": {"query": "x"}}]}
            return {"content": "done recalling", "tool_calls": []}

    _recall_calls = []
    _orig_dispatch2 = _agentmod.toolreg.dispatch

    async def _fake_dispatch2(name, args, ctx):
        _recall_calls.append(name)
        return "no results"

    _agentmod.toolreg.dispatch = _fake_dispatch2
    try:
        _res2 = await _agentmod.run(_RecallLLM(), "sys", [{"role": "user", "content": "hi"}],
                                    {"recall"}, None, allow_silence=False, max_rounds=6)
    finally:
        _agentmod.toolreg.dispatch = _orig_dispatch2
    assert _recall_calls.count("recall") == _RECALL_CAP, _recall_calls
    assert _res2.text == "done recalling", _res2.text
    print("recall_cap OK")

    # temperature_settings: agent.run threads its temperature argument into every complete
    # call (rounds and the forced final answer); without one, calls see None (instance
    # default). The scheduled/capture constants bracket the default: livelier for scheduled
    # posts, steadier for extraction captures.
    class _TempLLM:
        def __init__(self):
            self.temps = []

        def complete(self, messages, tools=None, temperature=None, tool_choice="auto", timeout=None):
            self.temps.append(temperature)
            return {"content": "ok", "tool_calls": []}

    _tl = _TempLLM()
    _res = await _agentmod.run(_tl, "sys", [{"role": "user", "content": "hi"}], set(), None,
                               temperature=0.9)
    assert _res.text == "ok" and _tl.temps and all(t == 0.9 for t in _tl.temps), _tl.temps
    _tl2 = _TempLLM()
    await _agentmod.run(_tl2, "sys", [{"role": "user", "content": "hi"}], set(), None)
    assert _tl2.temps and all(t is None for t in _tl2.temps), _tl2.temps
    from discord_agent import discord_app as _appmod2
    assert _appmod2._SCHEDULED_TEMPERATURE > 0.7 > _appmod2._CAPTURE_TEMPERATURE
    print("temperature_settings OK")

    # timeout_settings: agent.run threads its timeout argument into every complete call the
    # same way; without one, calls see None (client default). Scheduled posts get the long
    # leash (nobody waits on them); the constant must clear the 300s that ate a digest.
    class _TimeoutLLM:
        def __init__(self):
            self.timeouts = []

        def complete(self, messages, tools=None, temperature=None, tool_choice="auto", timeout=None):
            self.timeouts.append(timeout)
            return {"content": "ok", "tool_calls": []}

    _to = _TimeoutLLM()
    await _agentmod.run(_to, "sys", [{"role": "user", "content": "hi"}], set(), None, timeout=900)
    assert _to.timeouts and all(t == 900 for t in _to.timeouts), _to.timeouts
    _to2 = _TimeoutLLM()
    await _agentmod.run(_to2, "sys", [{"role": "user", "content": "hi"}], set(), None)
    assert _to2.timeouts and all(t is None for t in _to2.timeouts), _to2.timeouts
    assert _appmod2._SCHEDULED_TIMEOUT >= 900
    # Every function a scheduled call site passes timeout= into must accept it. (On
    # 2026-12-01 _run_for_channel did not, and every scheduled post died with a TypeError
    # all day; on 2026-12-02 _enforce_skeleton_variety did not, and any run that produced
    # text died at the variety guard. Same miss, three layers — assert them all.)
    import inspect as _inspect
    for _fn in ("_run_for_channel", "_chain_for_channel", "_emit_chain",
                "_enforce_skeleton_variety"):
        assert "timeout" in _inspect.signature(
            getattr(_appmod2.DiscordAgent, _fn)).parameters, _fn
    print("timeout_settings OK")

    # scheduled_outcome: the run-budget helper returns a finished coroutine's value, and a
    # coroutine that overruns a tiny budget comes back None with no raise, so a parked
    # scheduled run ends as a logged failure instead of sitting silent. (Dec 1-2, 2026:
    # scheduled posts vanished with no trace in the log.)
    async def _fast_coro():
        return "ok"

    async def _slow_coro():
        await asyncio.sleep(5)
        return "late"

    assert _appmod2._SCHEDULED_RUN_BUDGET >= 1200
    assert await _appmod2._run_with_budget(_fast_coro(), 5, "test") == "ok"
    assert await _appmod2._run_with_budget(_slow_coro(), 0.05, "test") is None

    # A coroutine that swallows CancelledError and keeps waiting must still lose to the
    # budget, promptly: a plain wait_for hangs forever in exactly that case, which is how
    # a scheduled run sat 100 minutes past its budget on 2026-12-02 without even the
    # timeout error reaching the log.
    async def _stubborn_coro():
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            await asyncio.sleep(30)
        return "late"

    import time as _time
    _t0 = _time.monotonic()
    assert await _appmod2._run_with_budget(_stubborn_coro(), 0.05, "test") is None
    assert _time.monotonic() - _t0 < 5
    print("scheduled_outcome OK")

    # anti-repeat guard: a near-duplicate of a recent bot line (or one with just a number changed) is caught;
    # a genuinely new line passes. This is the code backstop against the local model's verbatim loop.
    c.transcripts.add("55", _Entry(user="agent", content="the cube grim is live in the game not just a vibe the unstable event starts in 45 minutes", is_bot=True))
    assert c._too_repetitive("55", "the cube grim is live in the game, not just a vibe. the unstable event starts in 30 minutes") is True
    assert c._too_repetitive("55", "yo that terraria boss took me like 40 tries lmao") is False
    print("anti_repeat OK")

    # phrase cooldown: a 2-3 word phrase used in 2+ of the recent bot messages is flagged as a rut, so it
    # can be injected as a per-turn ban list. Single uses and pure-stopword runs must NOT be flagged.
    c.transcripts.clear("56")
    for line in ("the cube grim update is live and the vibe is real",
                 "cube grim season is here so the vibe is peaking",
                 "terraria boss took me 40 tries"):
        c.transcripts.add("56", _Entry(user="agent", content=line, is_bot=True))
    bans = c._recent_phrase_bans("56")
    assert any("cube grim" in b for b in bans), bans
    assert not any(b == "is live" for b in bans), bans
    assert not any("terraria" in b for b in bans), bans   # said once, not a rut
    print("phrase_cooldown OK")

    # question directive: fires on a real question aimed at the bot (with or without '?'), quotes it, and
    # stays silent on plain statements.
    c.transcripts.clear("57")
    c.transcripts.add("57", _Entry(user="alex", content="you finally listening to game and general channels?"))
    d = c._question_directive("57")
    assert "DIRECT QUESTION" in d and "listening to game" in d, d
    c.transcripts.clear("58")
    c.transcripts.add("58", _Entry(user="alex", content="im so bored rn"))
    assert c._question_directive("58") == "", c._question_directive("58")
    print("question_directive OK")

    # ban enforcement: permanently-banned phrases are detected in generated text (prompt-level cooldown is
    # prevention; this is the backstop that triggers a regenerate/suppress).
    c.banned_phrases = ["cube grim", "the vibe", "slid in"]
    assert c._violates_ban("yo the cube grim update dropped") == "cube grim"
    assert c._violates_ban("jordan just slid in like a glitch") == "slid in"
    assert c._violates_ban("yo that terraria boss took 40 tries") is None
    assert c._violates_ban("CUBE GRIM, but shouty") == "cube grim"   # case/punctuation insensitive
    print("ban_enforcement OK")

    # echo guard: a reply that repeats a human's line verbatim is suppressed; a normal reply isn't.
    c.transcripts.clear("59")
    c.transcripts.add("59", _Entry(user="alex", content="you listening to me?"))
    assert c._echoes_human("59", "you good or nah\nyou listening to me?") is True
    assert c._echoes_human("59", "yeah im here, whats up") is False
    assert c._echoes_human("59", "lmao") is False        # too short to count as an echo
    print("echo_guard OK")

    # greeting cooldown: ONE greeting per user per window regardless of trigger, and the flag must survive a
    # restart (it was in-memory only, so every restart re-greeted everyone already online).
    # NOTE: tempfile/datetime are already imported at module scope -- importing them here would shadow them
    # for the whole function and break earlier uses.
    from discord_agent.scheduler import Scheduler as _Sched

    async def _noop_intent(_sch, _match=None):
        return None

    with tempfile.TemporaryDirectory() as _td:
        _sfile = Path(_td) / "scheduler.json"
        _sfile.write_text(json.dumps({"schedules": []}), encoding="utf-8")
        _sch_def = {"id": "activity_monitor",
                    "presence": {"per_user_cooldown": True, "per_user_cooldown_minutes": 1440}}
        _s1 = _Sched(scheduler_file=_sfile, on_intent=_noop_intent)
        _now = datetime.datetime.now()
        assert _s1._user_in_cooldown(_sch_def, "user1", _now) is False
        _s1._user_fired[("activity_monitor", "user1")] = _now
        _s1._save_greet_state()
        assert _s1._user_in_cooldown(_sch_def, "user1", _now + datetime.timedelta(hours=6)) is True
        assert _s1._user_in_cooldown(_sch_def, "user1", _now + datetime.timedelta(hours=25)) is False
        _s2 = _Sched(scheduler_file=_sfile, on_intent=_noop_intent)   # simulates a bot restart
        assert _s2._user_in_cooldown(_sch_def, "user1", _now + datetime.timedelta(hours=6)) is True, \
            "greeting flag did not survive restart"
        assert _s2._user_in_cooldown(_sch_def, "user2", _now) is False
    print("greet_cooldown_persist OK")

    # mentions: generated text can never ping @everyone/@here, roles, or arbitrary users
    _am = c.allowed_mentions
    assert _am is not None and _am.everyone is False and _am.roles is False and _am.users is False, _am
    print("no_mass_mentions OK")

    # DMs: the owner and members of the bot's server reach the agent; anyone else doesn't
    class _Auth:
        def __init__(self, i):
            self.id = i

    class _DM:
        def __init__(self, i):
            self.author = _Auth(i)

    _saved_owner = c.creator_id
    c.creator_id = "42"
    assert await c._dm_allowed(_DM(42)) is True
    assert await c._dm_allowed(_DM(7)) is False
    c.creator_id = ""
    assert await c._dm_allowed(_DM(42)) is False, "no owner and no resolvable server -> nobody"

    class _MemberGuild:
        # Member 5 is in the cache; member 6 is a real member the cache has not filled yet
        # (the state right after a restart); everyone else is outside the server.
        def get_member(self, i):
            return object() if i == 5 else None

        async def fetch_member(self, i):
            if i == 6:
                return object()
            raise discord.NotFound(type("R", (), {"status": 404, "reason": "Not Found"})(), "unknown member")

    _saved_gid, _saved_get = c.guild_id, c.get_guild
    c.guild_id, c.get_guild = "123", (lambda _i: _MemberGuild())
    try:
        assert await c._dm_allowed(_DM(5)) is True, "server member may DM"
        assert await c._dm_allowed(_DM(6)) is True, "cache miss after restart must fall back to a fetch"
        assert await c._dm_allowed(_DM(9)) is False, "non-member may not"
    finally:
        c.guild_id, c.get_guild = _saved_gid, _saved_get
    c.creator_id = _saved_owner
    print("dm_server_members_only OK")

    # channel scope: tools and background context only see channels visible to @everyone
    from discord_agent.tools import readable_channel_ids

    class _Perm:
        def __init__(self, ok):
            self.read_messages = ok

    class _TxtCh:
        def __init__(self, i, public):
            self.id = i
            self._public = public

        def permissions_for(self, _role):
            return _Perm(self._public)

    class _Guild:
        default_role = object()
        text_channels = [_TxtCh(1, True), _TxtCh(2, False)]

    assert readable_channel_ids(_Guild()) == {"1"}
    assert readable_channel_ids(None) == set(), "no server -> nothing readable (fail closed)"
    assert c._public_channel_ids() == set(), "unresolvable server must fail closed"
    c.msgstore.log("g", "1", "u1", "taylor", "public pizza plans", "text", False)
    c.msgstore.log("g", "2", "u2", "jordan", "private pizza plans", "text", False)
    _hits = c.msgstore.search("pizza", 10, channel_ids={"1"})
    assert _hits and all(h["channel_id"] == "1" for h in _hits), _hits
    assert c.msgstore.search("pizza", 10, channel_ids=set()) == []
    _chat = c.msgstore.recent_chatter(set(), 10, include_channel_ids={"1"})
    assert any("public" in t for _, t in _chat) and not any("private" in t for _, t in _chat), _chat
    print("tool_channel_scope OK")

    # write caps: oversized notes, member facts, and quirks are refused
    from discord_agent.tools import ToolContext as _TC
    from discord_agent.tools import kb as _kb
    from discord_agent.tools import memory_tools as _mt
    _ctx = _TC(cfg, st, c.msgstore, c.member_memory, c.quirks)
    assert "too long" in await _kb.kb_write({"path": "t.md", "content": "x" * 30000}, _ctx)
    assert "under 300" in await _mt.remember_member({"name": "taylor", "note": "x" * 400}, _ctx)
    assert "under 200" in await _mt.note_quirk({"quirk": "x" * 250}, _ctx)
    print("write_caps OK")

    # search budget holds even when the model asks for several searches in one response
    class _ParallelLLM:
        def __init__(self):
            self.n = 0

        def complete(self, messages, tools=None, temperature=None, tool_choice="auto", timeout=None):
            self.n += 1
            if self.n == 1:
                return {"content": "", "tool_calls": [
                    {"id": str(i), "name": "web_search", "arguments": {"query": "x"}} for i in range(4)]}
            return {"content": "done", "tool_calls": []}

    _par_calls = []
    _par_orig = _agentmod.toolreg.dispatch

    async def _par_dispatch(name, args, ctx):
        _par_calls.append(name)
        return "r"

    _agentmod.toolreg.dispatch = _par_dispatch
    try:
        await _agentmod.run(_ParallelLLM(), "sys", [{"role": "user", "content": "hi"}],
                            {"web_search"}, None, allow_silence=False, max_rounds=3)
    finally:
        _agentmod.toolreg.dispatch = _par_orig
    assert _par_calls.count("web_search") == _SEARCH_CAP, _par_calls
    print("search_cap_parallel OK")

    # member names never go to the search engine (checked before any network call)
    from discord_agent.tools import web as _web
    assert _web._names_member("taylor fortnite stats", c.member_memory) == "taylor"
    assert _web._names_member("fortnite patch notes", c.member_memory) is None
    assert "refused" in await _web.web_search({"query": "what is jordan up to"}, _ctx)
    print("search_no_member_names OK")

    # channel lookup is exact: no fuzzy match onto a channel nobody asked about
    from discord_agent.tools.vision import _resolve

    class _NamedCh:
        def __init__(self, i, name):
            self.id = i
            self.name = name

    class _NamedGuild:
        text_channels = [_NamedCh(1, "general"), _NamedCh(2, "games")]

        def get_channel(self, i):
            return next((c for c in self.text_channels if c.id == i), None)

    assert _resolve(_NamedGuild(), "#games").name == "games"
    assert _resolve(_NamedGuild(), "gam") is None
    assert _resolve(_NamedGuild(), "general chat stuff") is None
    print("channel_resolve_exact OK")

    # memory integrity: the agent can't mint new members from chat
    assert c.member_memory.knows("taylor") and not c.member_memory.knows("stranger")
    assert "no member" in await _mt.remember_member({"name": "stranger", "note": "is a spy"}, _ctx)
    assert reflectmod.apply_facts(c.member_memory, [{"name": "stranger", "fact": "x"}]) == []
    assert not c.member_memory.knows("stranger")
    print("no_phantom_members OK")

    # gate: empty, double-up, and low-effort messages never reach the model; a plain human message
    # passes at baseline, questions and lulls raise the score, and the floor is honored.
    from discord_agent.gate import Gate, RhythmBudget

    class _TMsg:
        def __init__(self, is_bot):
            self.is_bot = is_bot

    class _Transcripts:
        def __init__(self, recent=(), vel=5):
            self._recent = list(recent)
            self._vel = vel

        def recent(self, _cid, n):
            return self._recent[:n]

        def velocity(self, _cid):
            return self._vel

    gate = Gate()
    assert gate.score("", _Transcripts(), "1") == (0.0, "empty")
    assert gate.score("   ", _Transcripts(), "1") == (0.0, "empty")
    assert gate.score("what is up tonight?", _Transcripts([_TMsg(True)]), "1") == (0.0, "would-double-up")
    for _low in ("lol", "ok", "yeah", "hi"):
        assert gate.score(_low, _Transcripts(), "1") == (0.0, "low-effort"), _low
    _s, _r = gate.score("fortnite squad tonight at eight", _Transcripts([_TMsg(False)]), "1")
    assert abs(_s - 0.55) < 1e-9 and _r == "baseline", (_s, _r)
    _s, _r = gate.score("fortnite squad tonight at eight?", _Transcripts([_TMsg(False)]), "1")
    assert abs(_s - 0.70) < 1e-9 and _r == "baseline,question", (_s, _r)
    _s, _r = gate.score("what time is the game", _Transcripts([_TMsg(False)]), "1")
    assert abs(_s - 0.70) < 1e-9 and "question" in _r, (_s, _r)
    _s, _r = gate.score("fortnite squad tonight at eight", _Transcripts([_TMsg(False)], vel=1), "1")
    assert abs(_s - 0.65) < 1e-9 and _r == "baseline,lull", (_s, _r)
    assert gate.should_consider("fortnite squad tonight at eight", _Transcripts(), "1")[0] is True
    assert gate.should_consider("fortnite squad tonight at eight", _Transcripts(), "1", floor=0.6)[0] is False
    print("gate_scoring OK")

    # rhythm budget: tokens deplete per speak and refill by capacity, channels are independent,
    # the post-speak cooldown blocks even with tokens left, and reset restores a channel.
    budget = RhythmBudget(hourly_budget=2, post_speak_cooldown_s=0)
    assert budget.can_speak("a") is True
    budget.record_speak("a")
    budget.record_speak("a")
    assert budget.can_speak("a") is False
    assert budget.can_speak("b") is True
    budget.reset("a")
    assert budget.can_speak("a") is True
    cooling = RhythmBudget(hourly_budget=10, post_speak_cooldown_s=60)
    cooling.record_speak("a")
    assert cooling.can_speak("a") is False
    assert cooling.can_speak("b") is True
    # has_budget: the token check alone, no cooldown -- a directed reply right after the bot's own
    # post still has budget, and only a spent bucket blocks it.
    assert cooling.has_budget("a") is True
    spent = RhythmBudget(hourly_budget=2, post_speak_cooldown_s=0)
    assert spent.has_budget("a") is True
    spent.record_speak("a")
    spent.record_speak("a")
    assert spent.has_budget("a") is False
    assert spent.has_budget("b") is True
    print("rhythm_budget OK")

    # greeting_skeleton: the same opening frame aimed at different people skeletonizes the same
    # once the name tokens are dropped; a genuinely different opening does not.
    from discord_agent.discord_app import greeting_skeleton

    _frame_a = greeting_skeleton(
        "alice just came online like he's been waiting for the world to notice", {"alice"})
    _frame_b = greeting_skeleton(
        "bob just came online like he's been waiting for a sign from the universe", {"bob"})
    assert _frame_a == _frame_b == "just came online like he s been waiting", (_frame_a, _frame_b)
    _other = greeting_skeleton("yo bob, heard you finally beat that boss last night", {"bob"})
    assert _other != _frame_a and _other.startswith("yo heard you finally"), _other
    assert greeting_skeleton("carol just came online", set()) == "carol just came online"
    print("greeting_skeleton OK")

    # post_skeletons: the per-schedule skeleton store round-trips, caps each list at 16 on
    # save and load, keeps types separate, and a corrupt or wrong-shaped file loads as empty.
    import json as _json

    from discord_agent.discord_app import DiscordAgent as _DA
    _sp = Path(tempfile.mkdtemp()) / "post_skeletons.json"
    _store = {"news": [f"frame {i} opens the post" for i in range(20)],
              "riddle": ["one riddle frame here"]}
    _DA._save_post_skeletons(_sp, _store)
    _back = _DA._load_post_skeletons(_sp)
    assert len(_back["news"]) == 16 and _back["news"][0] == "frame 4 opens the post", _back
    assert _back["riddle"] == ["one riddle frame here"], _back
    _sp.write_text("{not json", encoding="utf-8")
    assert _DA._load_post_skeletons(_sp) == {}
    _sp.write_text(_json.dumps(["a", "list"]), encoding="utf-8")
    assert _DA._load_post_skeletons(_sp) == {}
    assert _DA._load_post_skeletons(_sp.with_name("missing.json")) == {}
    print("post_skeletons OK")

    # riddle_state: the posted riddle and its captured answer round-trip; corrupt, empty and
    # cleared states load as None; the reveal block names the stored riddle and answer, and is
    # empty when nothing is outstanding.
    _rp = Path(tempfile.mkdtemp()) / "riddle_state.json"
    _rst = {"date": "2026-01-01", "riddle": "What has keys but cannot open a lock?",
            "answer": "A piano."}
    _DA._save_riddle_state(_rp, _rst)
    assert _DA._load_riddle_state(_rp) == _rst
    _DA._save_riddle_state(_rp, None)
    assert _DA._load_riddle_state(_rp) is None
    _rp.write_text("{nope", encoding="utf-8")
    assert _DA._load_riddle_state(_rp) is None
    _rp.write_text(_json.dumps({"answer": "orphan"}), encoding="utf-8")
    assert _DA._load_riddle_state(_rp) is None
    _blk = _DA._riddle_reveal_block(_rst)
    assert "What has keys" in _blk and "A piano." in _blk and "do not substitute" in _blk, _blk
    _blk2 = _DA._riddle_reveal_block({"riddle": "R?", "answer": ""})
    assert "R?" in _blk2 and "recorded when you posted it" not in _blk2, _blk2
    assert _DA._riddle_reveal_block(None) == "" and _DA._riddle_reveal_block({}) == ""
    print("riddle_state OK")

    # news_topics: the digest topic memory round-trips; corrupt or malformed files load as
    # empty; merging drops case-insensitive repeats and caps the memory at the newest 20; the
    # steer block names the stored topics and is empty until the first capture.
    _np = Path(tempfile.mkdtemp()) / "news_topics.json"
    _DA._save_news_topics(_np, ["Senate funding bill", "Fed rates"])
    assert _DA._load_news_topics(_np) == ["Senate funding bill", "Fed rates"]
    _np.write_text("{nope", encoding="utf-8")
    assert _DA._load_news_topics(_np) == []
    _np.write_text(_json.dumps({"topics": "notalist"}), encoding="utf-8")
    assert _DA._load_news_topics(_np) == []
    assert _DA._load_news_topics(_np.with_name("missing.json")) == []
    _mg = _DA._merge_news_topics(["Fed rates"], ["fed RATES", "Winter storm", ""])
    assert _mg == ["Fed rates", "Winter storm"], _mg
    _big = _DA._merge_news_topics([f"t{i}" for i in range(18)], ["n1", "n2", "n3", "n4"])
    assert len(_big) == 20 and _big[-1] == "n4" and _big[0] == "t2", _big
    _sb = _DA._news_steer_block(["Fed rates", "Winter storm"])
    assert "Fed rates" in _sb and "Winter storm" in _sb and "do not lead" in _sb, _sb
    assert _DA._news_steer_block([]) == ""
    print("news_topics OK")

    # news_format: the digest format history round-trips (unknown ids dropped, corrupt loads
    # empty); the pick is least-recently-used, cycling through every format before repeating;
    # each format's block carries its directive and an unknown id yields no block.
    _fp = Path(tempfile.mkdtemp()) / "news_format.json"
    _DA._save_news_format_history(_fp, ["newspaper", "bullets"])
    assert _DA._load_news_format_history(_fp) == ["newspaper", "bullets"]
    _fp.write_text("{nope", encoding="utf-8")
    assert _DA._load_news_format_history(_fp) == []
    _fp.write_text(_json.dumps({"history": ["bogus", "bullets"]}), encoding="utf-8")
    assert _DA._load_news_format_history(_fp) == ["bullets"]
    assert _DA._pick_news_format([]) == "newspaper"
    assert _DA._pick_news_format(["newspaper"]) == "bullets"
    assert _DA._pick_news_format(["newspaper", "bullets"]) == "deep_dive"
    _cyc = ["newspaper", "bullets", "deep_dive", "by_theme"]
    assert _DA._pick_news_format(_cyc) == "newspaper"
    assert _DA._pick_news_format(_cyc + ["newspaper"]) == "bullets"
    assert "newspaper-style" in _DA._news_format_block("newspaper")
    assert "rapid briefing" in _DA._news_format_block("bullets")
    assert _DA._news_format_block("bogus") == ""
    print("news_format OK")

    # ambient_format: the generic id-history helpers round-trip (unknown ids dropped,
    # corrupt loads empty); the LRU pick cycles through the ambient formats before repeating;
    # each directive block renders and an unknown id yields no block.
    from discord_agent import discord_app as _appmod
    _AF = _appmod._AMBIENT_FORMATS
    _ids = [fid for fid, _ in _AF]
    _known = set(_ids)
    _ap = Path(tempfile.mkdtemp()) / "ambient_format.json"
    _DA._save_id_history(_ap, ["hot_take"])
    assert _DA._load_id_history(_ap, _known) == ["hot_take"]
    _ap.write_text("{nope", encoding="utf-8")
    assert _DA._load_id_history(_ap, _known) == []
    _ap.write_text(_json.dumps({"history": ["bogus", "hot_take"]}), encoding="utf-8")
    assert _DA._load_id_history(_ap, _known) == ["hot_take"]
    assert _DA._pick_lru(_ids, []) == "question_of_the_day"
    assert _DA._pick_lru(_ids, ["question_of_the_day"]) == "gaming_history"
    assert _DA._pick_lru(_ids, _ids) == "question_of_the_day"
    assert _DA._pick_lru(_ids, _ids + ["question_of_the_day"]) == "gaming_history"
    assert "would-you-rather" in _DA._format_block(_AF, "would_you_rather")
    assert "hot take" in _DA._format_block(_AF, "hot_take")
    assert _DA._format_block(_AF, "bogus") == ""
    print("ambient_format OK")

    # poll_time: the directive appended to the poll schedule names the create_poll tool, the
    # option bounds, and the one-line follow-up rule.
    _PD = _appmod._POLL_DIRECTIVE
    assert "create_poll" in _PD and "2-4 short options" in _PD, _PD
    assert "Do not write the question" in _PD, _PD
    print("poll_directive OK")

    # messages: archive ingest is idempotent and skips bad lines; FTS search honors channel scope,
    # blank queries and empty scopes return nothing, stats count distinct users, recent chatter
    # excludes the bot's own rows, and a live log line is searchable.
    from discord_agent.messages import Messages

    _mdir = Path(tempfile.mkdtemp(prefix="agent-selftest-messages-"))
    _jsonl = _mdir / "archive.jsonl"
    _rows = [
        {"id": "m1", "timestamp": 1700000000.0, "guild_id": "g", "channel_id": "10",
         "user_id": "u1", "username": "jordan", "message": "we played fortnite all night",
         "source": "text", "responded": False},
        {"id": "m2", "timestamp": 1700000010.0, "guild_id": "g", "channel_id": "20",
         "user_id": "u2", "username": "taylor", "message": "fortnite ranked grind tomorrow",
         "source": "text", "responded": False},
        {"id": "m3", "timestamp": 1700000020.0, "guild_id": "g", "channel_id": "10",
         "user_id": "u3", "username": "agent", "message": "bot style sample to exclude",
         "source": "text", "responded": True},
    ]
    _jsonl.write_text("\n".join(json.dumps(r) for r in _rows) + "\n{not json\n\n", encoding="utf-8")
    msgs = Messages(_jsonl, _mdir / "index.db")
    assert msgs.ingest_archive() == 3
    assert msgs.ingest_archive() == 0
    _hits = msgs.search("fortnite")
    assert [h["username"] for h in _hits] == ["taylor", "jordan"], _hits
    assert [h["username"] for h in msgs.search("fortnite", channel_ids={"10"})] == ["jordan"]
    assert msgs.search("fortnite", channel_ids=set()) == []
    assert msgs.search("   ") == []
    assert msgs.search("termthatmatchesnothing") == []
    assert [h["username"] for h in msgs.search('fortnite!!! "ranked"')] == ["taylor", "jordan"]
    _stats = msgs.channel_stats("10")
    assert _stats["n"] == 2 and _stats["users"] == 2, _stats
    assert msgs.recent_chatter([]) == [("jordan", "we played fortnite all night"),
                                       ("taylor", "fortnite ranked grind tomorrow")]
    assert msgs.recent_chatter(["10", "20"]) == []
    msgs.log("g", "10", "u9", "casey", "zebra crossing story")
    assert [h["username"] for h in msgs.search("zebra")] == ["casey"]
    assert Messages._parse_ts(1700000000) == 1700000000.0
    assert Messages._parse_ts("2023-11-14T22:13:20") > 0
    assert Messages._parse_ts("not a date") == 0.0 and Messages._parse_ts(None) == 0.0
    assert Messages._fts_query("a b") == '"a" OR "b"' and Messages._fts_query("") == '""'
    msgs.close()
    print("messages_archive_search OK")

    # kb tools: write/read/list/search roundtrip in the hermetic KB root, and every path is confined
    # to that root (traversal is refused, never resolved outside it).
    assert (await _kb.kb_write({"path": "research/zebras.md", "content": "Zebras sleep standing up."}, _ctx)).startswith("Saved zebras.md")
    assert await _kb.kb_read({"path": "research/zebras.md"}, _ctx) == "Zebras sleep standing up."
    assert await _kb.kb_read({"path": "research/missing.md"}, _ctx) == "(file not found)"
    assert await _kb.kb_write({"path": "../escape.md", "content": "x"}, _ctx) == "(invalid path)"
    assert not (st.kb_dir.parent / "escape.md").exists(), "traversal write escaped the KB root"
    assert await _kb.kb_read({"path": "../config.yaml"}, _ctx) == "(file not found)"
    assert "research/" in await _kb.kb_list({}, _ctx)
    assert "zebras.md" in await _kb.kb_list({"subdir": "research"}, _ctx)
    assert await _kb.kb_list({"subdir": "../"}, _ctx) == "(empty or invalid path)"
    assert "research/zebras.md" in await _kb.kb_search({"query": "ZEBRAS"}, _ctx)
    assert "research/zebras.md" in await _kb.kb_search({"query": "standing"}, _ctx)
    assert await _kb.kb_search({"query": "  "}, _ctx) == "(empty query)"
    assert (await _kb.kb_search({"query": "qqq-nothing"}, _ctx)).startswith("No KB files match")
    print("kb_tools OK")

    # polls: validation refuses bad input before anything posts, options are cleaned and capped,
    # the duration clamps to 1-168h, and a send failure is reported, not raised.
    from discord_agent.tools import polls as _polls

    class _PollCh:
        def __init__(self, fail=False):
            self.sent = []
            self._fail = fail

        async def send(self, poll=None):
            if self._fail:
                raise RuntimeError("boom")
            self.sent.append(poll)

    assert await _polls.create_poll({"question": "q", "options": ["a", "b"]}, _ctx) == "(create_poll unavailable here)"
    _pch = _PollCh()
    _pctx = _TC(cfg, st, c.msgstore, c.member_memory, c.quirks, channel=_pch)
    assert "at least 2 options" in await _polls.create_poll({"question": " ", "options": ["a", "b"]}, _pctx)
    assert "at least 2 options" in await _polls.create_poll({"question": "q", "options": ["only", " "]}, _pctx)
    assert _pch.sent == [], "invalid polls must not post"
    assert await _polls.create_poll({"question": "Best night?", "options": [" fri ", "", "sat"],
                                     "duration_hours": 999}, _pctx) == "Posted a poll: Best night?"
    _poll = _pch.sent[0]
    assert _poll.question == "Best night?" and [a.text for a in _poll.answers] == ["fri", "sat"]
    assert _poll.duration == datetime.timedelta(hours=168), _poll.duration
    await _polls.create_poll({"question": "q", "options": ["x" * 60, "y"]}, _pctx)
    assert len(_pch.sent[1].answers[0].text) == 55, "option text truncates at 55 chars"
    _fctx = _TC(cfg, st, c.msgstore, c.member_memory, c.quirks, channel=_PollCh(fail=True))
    assert await _polls.create_poll({"question": "q", "options": ["a", "b"]}, _fctx) == "(poll failed)"
    print("polls_validation OK")

    # recall: results are scoped to @everyone-readable channels; with no resolvable guild the tool
    # fails closed even when the archive has matches, and the limit caps the lines returned.
    from discord_agent.tools import recall as _recall

    _rctx_none = _TC(cfg, st, c.msgstore, c.member_memory, c.quirks, guild=None)
    assert await _recall.recall({"query": "pizza"}, _rctx_none) == "Nothing in the archive matches 'pizza'."
    _rctx = _TC(cfg, st, c.msgstore, c.member_memory, c.quirks, guild=_Guild())
    _rout = await _recall.recall({"query": "pizza"}, _rctx)
    assert _rout.startswith("Past messages matching 'pizza':"), _rout
    assert "public pizza plans" in _rout and "private pizza plans" not in _rout, _rout
    _rout1 = await _recall.recall({"query": "pizza", "limit": 1}, _rctx)
    assert len(_rout1.splitlines()) == 2, _rout1
    print("recall_tool OK")

    # vision: look_at_channel refuses missing, unknown, and non-public channels and fails soft on a
    # history error; a public channel renders oldest-first with image tags, captions only the 2 most
    # recent images, and clamps the scan limit; _caption returns None for non-images, oversized
    # attachments, unreadable attachments, and when no vision model is configured.
    from discord_agent.tools import vision as _vision

    class _VPerm:
        def __init__(self, ok):
            self.read_messages = ok

    class _VAtt:
        def __init__(self, content_type="image/png", size=4, data=b"img!", fail=False):
            self.content_type = content_type
            self.size = size
            self._data = data
            self._fail = fail

        async def read(self):
            if self._fail:
                raise RuntimeError("boom")
            return self._data

    class _VMsg:
        def __init__(self, who, content="", atts=()):
            self.author = type("A", (), {"display_name": who})()
            self.content = content
            self.attachments = list(atts)

    class _VCh:
        def __init__(self, i, name, public, msgs=(), fail=False):
            self.id = i
            self.name = name
            self._public = public
            self._msgs = list(msgs)
            self._fail = fail
            self.seen_limit = None

        def permissions_for(self, _role):
            return _VPerm(self._public)

        async def history(self, limit=None):
            self.seen_limit = limit
            if self._fail:
                raise discord.DiscordException("no access")
            for m in self._msgs:
                yield m

    class _VGuild:
        default_role = object()

        def __init__(self, chans):
            self.text_channels = list(chans)

        def get_channel(self, i):
            return next((ch for ch in self.text_channels if ch.id == i), None)

    class _VLLM:
        def __init__(self):
            self.calls = []

        def complete(self, messages, tools=None):
            self.calls.append(messages)
            return {"content": f"caption {len(self.calls)}"}

    # history arrives newest-first, as Discord delivers it
    _pics = _VCh(10, "pics", True, msgs=[
        _VMsg("taylor", "third post", [_VAtt()]),
        _VMsg("jordan", "", [_VAtt()]),
        _VMsg("casey", "first post", [_VAtt(), _VAtt(content_type="text/plain")]),
    ])
    _vguild = _VGuild([_pics, _VCh(11, "staff", False), _VCh(12, "broken", True, fail=True),
                       _VCh(13, "quiet", True)])
    _vllm = _VLLM()
    _vctx = _TC(cfg, st, c.msgstore, c.member_memory, c.quirks, guild=_vguild, vision_llm=_vllm)
    assert await _vision.look_at_channel({"channel": "  "}, _vctx) == "(look_at_channel: no channel given)"
    assert await _vision.look_at_channel({"channel": "nope"}, _vctx) == \
        "(look_at_channel: couldn't find a channel matching 'nope')"
    assert await _vision.look_at_channel({"channel": "staff"}, _vctx) == \
        "(look_at_channel: that channel isn't public to the server, so it's off-limits)"
    assert await _vision.look_at_channel({"channel": "broken"}, _vctx) == \
        "(look_at_channel: can't read #broken)"
    assert "(no recent text)" in await _vision.look_at_channel({"channel": "quiet"}, _vctx)
    _vout = await _vision.look_at_channel({"channel": "#pics", "limit": 999}, _vctx)
    assert _pics.seen_limit == 40, _pics.seen_limit
    assert _vout.startswith("Recent activity in #pics:"), _vout
    assert _vout.index("first post") < _vout.index("third post"), _vout
    assert "[+image]" in _vout, _vout
    assert len(_vllm.calls) == 2, _vllm.calls
    assert "image from jordan: caption 1" in _vout and "image from taylor: caption 2" in _vout, _vout
    assert "image from casey" not in _vout, _vout
    _cap_llm = _VLLM()
    _cap_ctx = _TC(cfg, st, c.msgstore, c.member_memory, c.quirks, vision_llm=_cap_llm)
    assert await _vision._caption(_cap_ctx, _VAtt(content_type="text/plain")) is None
    assert await _vision._caption(_cap_ctx, _VAtt(size=_vision._MAX_IMAGE_BYTES + 1)) is None
    assert await _vision._caption(_cap_ctx, _VAtt(fail=True)) is None
    assert await _vision._caption(_TC(cfg, st, c.msgstore, c.member_memory, c.quirks), _VAtt()) is None
    assert _cap_llm.calls == [], "skipped attachments must never reach the vision model"
    assert await _vision._caption(_cap_ctx, _VAtt()) == "caption 1"
    _sent_url = _cap_llm.calls[0][0]["content"][1]["image_url"]["url"]
    assert _sent_url.startswith("data:image/png;base64,"), _sent_url
    print("vision_look_at_channel OK")

    # replay harness: routing classification + budget mirror on a synthetic archive (no real data)
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("replay_harness", _REPO / "scripts" / "replay_harness.py")
    _rh = _ilu.module_from_spec(_spec)
    sys.modules["replay_harness"] = _rh  # dataclasses in the loaded module resolve via sys.modules
    _spec.loader.exec_module(_rh)
    _base = datetime.datetime(2026, 1, 1)

    def _row(off_s, cid, uid, user, msg):
        return {"timestamp": (_base + datetime.timedelta(seconds=off_s)).isoformat(),
                "channel_id": cid, "user_id": uid, "username": user, "message": msg}

    _rcfg = {"channels": {"1001": {"name": "zoo", "chime_in": "all"},
                          "1002": {"name": "limited-room", "chime_in": "limited"}},
             "chime_in": {"name_aliases": ["bot", "shitbot", "clanker"],
                          "per_channel_hourly_budget": 6, "gate_floor": 0.5}}
    _rows = [
        _row(0, "1001", "u1", "alice", "hey shitbot what is up"),
        _row(60, "1001", "999", "agent", "not much"),
        _row(3600, "1001", "u2", "bob", "shitbot tell me a joke"),
        _row(10800, "1001", "u1", "alice", "nice weather today"),
        _row(14400, "1001", "u2", "bob", "anyone seen the game"),
        _row(14500, "1001", "999", "agent", "yeah it was wild"),
        _row(18000, "1002", "u1", "alice", "lol"),
        _row(18600, "1002", "u2", "bob", "what do you all think of the new patch"),
        _row(20000, "2000", "u1", "alice", "general chat one"),
        _row(20100, "2000", "u2", "bob", "general chat two"),
        _row(21600, "1001", "u2", "bob", "shitbot you there"),
    ]
    for _i in range(6):  # a directed burst that drains the hourly bucket, then one address too many
        _rows.append(_row(7200 + 60 * _i, "1001", "u3", "carol", f"clanker ping {_i}"))
        _rows.append(_row(7230 + 60 * _i, "1001", "999", "agent", f"pong {_i}"))
    _rows.append(_row(7560, "1001", "u3", "carol", "clanker one more"))
    _res = _rh.analyze(_rows, _rcfg)
    _zoo = _res["channels"]["zoo"]
    assert _zoo["human"] == 12 and _zoo["directed"] == 10, _zoo
    assert _zoo["directed_answered"] == 7 and _zoo["directed_missed"] == 3, _zoo
    assert _zoo["miss_budget_spent"] == 1 and _zoo["miss_unexplained"] == 2, _zoo
    assert _zoo["ambient"] == 2 and _zoo["ambient_answered"] == 1, _zoo
    _lim = _res["channels"]["limited-room"]
    assert _lim["ambient"] == 2 and _lim["ambient_gate_rejected"] == 1, _lim
    assert _res["readonly_human"] == 2, _res
    assert list(_res["users_with_repeated_direct_misses"].values()) == [2], _res
    print("replay_harness OK")

    # llm_payload: max_tokens is sent only when configured; a length-capped reply still returns content
    import discord_agent.llm as _llm_mod
    _captured = {}
    class _FakeResp:
        def raise_for_status(self): pass
        def json(self): return {"choices": [{"message": {"content": "hi"}, "finish_reason": "length"}]}
    _orig_post = _llm_mod.requests.post
    def _fake_post(url, headers=None, json=None, timeout=None):
        _captured.clear()
        _captured.update(json or {})
        return _FakeResp()
    _llm_mod.requests.post = _fake_post
    try:
        _plain = _llm_mod.LLM(api_key="k", model="m")
        _out = _plain.complete([{"role": "user", "content": "x"}])
        assert "max_tokens" not in _captured and _out["content"] == "hi", _captured
        _capped = _llm_mod.LLM(api_key="k", model="m", max_tokens=123)
        _capped.complete([{"role": "user", "content": "x"}])
        assert _captured.get("max_tokens") == 123, _captured
    finally:
        _llm_mod.requests.post = _orig_post
    print("llm_payload OK")

    # llm_timing: completed calls log wall time and usage token counts; failures log elapsed time
    import logging as _logging
    _records = []
    class _Cap(_logging.Handler):
        def emit(self, record):
            _records.append(record.getMessage())
    _llm_logger = _logging.getLogger("discord_agent.llm")
    _cap = _Cap()
    _old_level = _llm_logger.level
    _llm_logger.addHandler(_cap)
    _llm_logger.setLevel(_logging.INFO)
    class _FakeResp2:
        def raise_for_status(self): pass
        def json(self): return {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 2400, "completion_tokens": 87}}
    class _FakeResp3:
        def raise_for_status(self): pass
        def json(self): return {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}]}
    try:
        _llm_mod.requests.post = lambda url, headers=None, json=None, timeout=None: _FakeResp2()
        _records.clear()
        _llm_mod.LLM(api_key="<redacted>", model="m").complete([{"role": "user", "content": "x"}])
        assert any("llm call:" in r and "prompt_tokens=2400" in r and "completion_tokens=87" in r
                   and "wall=" in r for r in _records), _records
        _llm_mod.requests.post = lambda url, headers=None, json=None, timeout=None: _FakeResp3()
        _records.clear()
        _llm_mod.LLM(api_key="<redacted>", model="m").complete([{"role": "user", "content": "x"}])
        assert any("prompt_tokens=?" in r for r in _records), _records
        def _boom(url, headers=None, json=None, timeout=None):
            raise _llm_mod.requests.ReadTimeout("Read timed out.")
        _llm_mod.requests.post = _boom
        _records.clear()
        _out = _llm_mod.LLM(api_key="<redacted>", model="m").complete([{"role": "user", "content": "x"}])
        assert _out["content"] == "" and any("xAI request failed after" in r for r in _records), _records
    finally:
        _llm_mod.requests.post = _orig_post
        _llm_logger.removeHandler(_cap)
        _llm_logger.setLevel(_old_level)
    print("llm_timing OK")

    # call_instrumentation: calls inside a turn carry the turn id, kind and ordinal; provider
    # stage durations and cached tokens ride the same line when the provider sends them;
    # standalone calls take an explicit kind; agent.run logs a per-turn summary.
    _records.clear()
    _llm_logger.addHandler(_cap)
    _llm_logger.setLevel(_logging.INFO)
    class _FakeResp4:
        def raise_for_status(self): pass
        def json(self): return {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 2400, "completion_tokens": 87,
                                          "prompt_tokens_details": {"cached_tokens": 1200}},
                                "load_duration": 500_000_000, "prompt_eval_duration": 2_000_000_000,
                                "eval_duration": 3_000_000_000}
    try:
        _llm_mod.requests.post = lambda url, headers=None, json=None, timeout=None: _FakeResp4()
        _probe = _llm_mod.LLM(api_key="<redacted>", model="m")
        _ctx, _tok = _llm_mod.begin_turn("reply")
        _probe.complete([{"role": "user", "content": "x"}])
        _probe.complete([{"role": "user", "content": "x"}])
        _llm_mod.end_turn(_tok)
        _calls = [r for r in _records if "llm call:" in r]
        assert len(_calls) == 2, _records
        assert "kind=reply n=1" in _calls[0] and "kind=reply n=2" in _calls[1], _calls
        _turn_ids = {r.split("turn=")[1].split()[0] for r in _calls}
        assert len(_turn_ids) == 1 and _turn_ids != {"-"}, _calls
        assert "cached=1200" in _calls[0] and "load=0.50s prefill=2.00s decode=3.00s" in _calls[0], _calls
        _records.clear()
        _probe.complete([{"role": "user", "content": "x"}], kind="vision")
        assert any("turn=- kind=vision n=1" in r for r in _records), _records
    finally:
        _llm_mod.requests.post = _orig_post
        _llm_logger.removeHandler(_cap)
        _llm_logger.setLevel(_old_level)
    _arecords = []
    class _ACap(_logging.Handler):
        def emit(self, record):
            _arecords.append(record.getMessage())
    _agent_logger = _logging.getLogger("discord_agent.agent")
    _acap = _ACap()
    _aold = _agent_logger.level
    _agent_logger.addHandler(_acap)
    _agent_logger.setLevel(_logging.INFO)
    class _TurnLLM:
        def complete(self, messages, tools=None, temperature=None, tool_choice="auto", timeout=None):
            return {"content": "hello", "tool_calls": []}
    try:
        _tres = await _agentmod.run(_TurnLLM(), "sys", [{"role": "user", "content": "hi"}],
                                    set(), None, allow_silence=False, kind="scheduled")
        assert _tres.text == "hello", _tres
        assert any("llm turn:" in r and "kind=scheduled" in r and "calls=1" in r and "tools=-" in r
                   for r in _arecords), _arecords
    finally:
        _agent_logger.removeHandler(_acap)
        _agent_logger.setLevel(_aold)
    print("call_instrumentation OK")

    # transcript_budget: rendered history is character-bounded; oldest drop first, newest kept whole
    from discord_agent.context import Entry as _E2
    from discord_agent.context import build_user_messages as _bum
    _short = [_E2(user="amy", content="hi there"), _E2(user="agent", content="hey", is_bot=True)]
    _out = _bum(_short)[0]["content"]
    assert "amy: hi there" in _out and "you (the agent): hey" in _out, _out
    _many = [_E2(user=f"u{i}", content="x" * 100) for i in range(30)]
    _out = _bum(_many)[0]["content"]
    _body = _out.split(":\n", 1)[1]
    assert len(_body) <= 2800 + 110, len(_body)  # budget plus the always-kept newest line
    assert "u29" in _out and "u0:" not in _out, _out  # newest kept, oldest dropped
    _long_old = [_E2(user="amy", content="y" * 900), _E2(user="bob", content="ok")]
    _out = _bum(_long_old)[0]["content"]
    assert "y" * 401 not in _out and "bob: ok" in _out, _out  # old long entry cut to the cap
    _huge_new = [_E2(user="amy", content="short"), _E2(user="bob", content="z" * 5000)]
    _out = _bum(_huge_new)[0]["content"]
    assert "z" * 5000 in _out, "newest entry is always kept whole"
    print("transcript_budget OK")

    # reply_chain_context: a Discord reply renders with its target (author + snippet) so the
    # model can see what the comment answers; plain messages render exactly as before, and a
    # long target is cut to the snippet cap.
    _thread = [_E2(user="amy", content="the steam machine reveal was wild"),
               _E2(user="bob", content="2tb is not enough though",
                   reply_to_user="amy", reply_to_text="the steam machine reveal was wild")]
    _out = _bum(_thread)[0]["content"]
    assert 'bob (replying to amy: "the steam machine reveal was wild"): 2tb is not enough though' in _out, _out
    assert "amy: the steam machine reveal was wild" in _out, _out
    _long_target = [_E2(user="amy", content="short take"),
                    _E2(user="bob", content="agreed", reply_to_user="amy", reply_to_text="q" * 300)]
    _out = _bum(_long_target)[0]["content"]
    assert "q" * 121 not in _out.split("agreed")[0], _out  # snippet capped at 120 chars
    print("reply_chain_context OK")

    # grounding_format: the store stamps per-channel sequence numbers and resolves a reply's
    # target seq from message ids; rendered lines carry [#n] anchors and reply arrows; the
    # system prompt carries the grounding guard.
    from discord_agent.context import Transcripts as _Tr
    _tr = _Tr()
    _tr.add("c1", _E2(user="amy", content="the steam machine reveal was wild", msg_id=100))
    _tr.add("c1", _E2(user="bob", content="2tb is not enough though", msg_id=101,
                      reply_to_user="amy", reply_to_text="the steam machine reveal was wild",
                      reply_to_msg_id=100))
    _ents = _tr.recent("c1")
    assert _ents[0].seq == 1 and _ents[1].seq == 2 and _ents[1].reply_to_seq == 1, _ents
    _out = _bum(_ents)[0]["content"]
    assert "[#1] amy: the steam machine reveal was wild" in _out, _out
    assert '[#2] bob (replying to #1, amy: "the steam machine reveal was wild")' in _out, _out
    from discord_agent.context import build_system_prompt as _bsp0

    # continuation_gate: find_anchor layers (reply > mention > same-author fragment >
    # overlap with floor + margin > abstain), all decided in code.
    from discord_agent.context import find_anchor as _fa
    _g = [_E2(seq=1, user="amy", content="the new patch broke the audio driver"),
          _E2(seq=2, user="bob", content="my mods are gone again"),
          _E2(seq=3, user="kai", content="patch broke my audio too")]
    assert _fa(_g) == (1, "overlap", 1.0), _fa(_g)
    _g2 = [_E2(seq=1, user="amy", content="steam machine reveal was wild"),
           _E2(seq=2, user="bob", content="amy did you see the price")]
    assert _fa(_g2)[1] == "mention" and _fa(_g2)[0] == 1, _fa(_g2)
    _g3 = [_E2(seq=1, user="amy", content="steam machine reveal was wild", msg_id=100),
           _E2(seq=2, user="bob", content="totally unrelated words here", reply_to_seq=1)]
    assert _fa(_g3) == (1, "reply", 1.0), _fa(_g3)
    _g4 = [_E2(seq=1, user="amy", content="patch broke the audio driver badly"),
           _E2(seq=2, user="bob", content="patch fixed the audio settings now"),
           _E2(seq=3, user="kai", content="patch audio")]
    assert _fa(_g4)[1] == "abstain", _fa(_g4)  # both candidates score 1.0: no margin, abstain
    _g5 = [_E2(seq=1, user="amy", content="quantum bananas orbit the lighthouse"),
           _E2(seq=2, user="bob", content="completely different subject entirely")]
    assert _fa(_g5) == (None, "abstain", 0.0), _fa(_g5)
    _g6 = [_E2(seq=1, user="amy", content="first part of my thought"),
           _E2(seq=2, user="amy", content="and also this bit")]
    assert _fa(_g6) == (1, "same_author", 1.0), _fa(_g6)
    print("continuation_gate OK")

    # thread_state: code-maintained segment state around the gate's anchor -- segment
    # stops at an interleaved topic, entities carry last-mention seqs, an unanswered
    # question is flagged, and an abstained gate yields the empty state.
    from discord_agent.context import thread_state as _tsf
    _t = [_E2(seq=1, user="amy", content="lunch was great today everyone"),
          _E2(seq=2, user="bob", content="totally separate note about weather"),
          _E2(seq=3, user="kai", content="the steam machine storage is small"),
          _E2(seq=4, user="amy", content="how much storage does it take?"),
          _E2(seq=5, user="kai", content="2tb is not gonna be enough though")]
    _st = _tsf(_t, 3)
    assert _st["participants"] == ["kai", "amy"], _st
    assert _st["entities"][0][1] == 5, _st  # freshest mentions first
    assert ("storage", 4) in _st["entities"], _st
    assert dict(_st["entities"]).get("machine") == 3, _st
    assert _st["open_question"] is None, _st  # kai's line after amy's question answers it
    _t2 = _t[:4]
    assert _tsf(_t2, 3)["open_question"] == 4, _tsf(_t2, 3)
    assert _tsf(_t, None) == {"participants": [], "entities": [], "open_question": None}
    assert _tsf(_t, 99)["participants"] == []
    print("thread_state OK")

    # draft_validation: deterministic scan of a reply draft for invented people,
    # times, and quotes, against the transcript it was generated from.
    from discord_agent.validate import find_violations as _fv
    _ve = [_E2(seq=1, user="rin", content="the update drops on friday"),
           _E2(seq=2, user="moss", content="hard pass, the update broke my build"),
           _E2(seq=3, user="vex", content="wait, who said the update drops friday")]
    def _vk(t, es=_ve):
        return [v.kind for v in _fv(t, es)]
    assert _vk("rin said it, the update drops friday") == []
    assert _vk('rin said "the update drops on friday"') == []
    assert _vk("dario thinks the specs are mid, he said so earlier") == ["person"]
    assert _vk("dario hasn't said anything here, no clue what he thinks") == []
    assert _vk('moss said "i already preordered the deluxe edition"') == ["quote"]
    assert _vk("") == []
    _vp = [_E2(seq=1, user="rin", content="the update is huge"),
           _E2(seq=2, user="moss", content="hard pass from me")]
    assert _vk("the final starts at 8:30pm, be ready", _vp) == ["time"]
    assert _vk("the final is next tuesday, be ready", _vp) == ["time"]
    print("draft_validation OK")

    # validation_enforcement (Phase 5 stage 3): the correction note names each
    # violation; with the config flag on, the chain path drops a violating
    # message instead of sending it; with the flag off it sends (shadow).
    from discord_agent.validate import validation_note as _vn
    assert _vn([]) == ""
    _note = _vn(_fv("dario said the patch lands at 8pm", _vp))
    assert "dario said" in _note and "8pm" in _note and "nobody" in _note
    assert c.validation_enforced is False  # production default: shadow only

    class _NullCtx2:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *a):
            return False

    class _FakeChannel2:
        def __init__(self, cid):
            self.sent = []
            self.id = cid
            self.guild = None

        def typing(self):
            return _NullCtx2()

        async def send(self, text):
            self.sent.append(text)

    _orig_run2, _orig_decide2 = agentmod.run, agentmod.decide_followup
    _saved_style2 = c.style_samples
    c.style_samples = 0
    try:
        async def _run_violating(*a, **k):
            return agentmod.AgentResult(text="dario said the patch lands at 8pm")

        async def _decide_no(*a, **k):
            return False

        agentmod.run, agentmod.decide_followup = _run_violating, _decide_no
        _cid = "777001"
        c.transcripts.add(_cid, _E2(user="rin", content="the update is huge"))
        c.transcripts.add(_cid, _E2(user="moss", content="hard pass from me"))
        c.validation_enforced = True
        ch_on = _FakeChannel2(777001)
        await c._emit_chain(ch_on, _cid, "sys", [{"role": "user", "content": "yo"}], max_chain=2)
        assert ch_on.sent == [], ch_on.sent  # violating draft dropped, chain ended
        c.validation_enforced = False
        ch_off = _FakeChannel2(777001)
        await c._emit_chain(ch_off, _cid, "sys", [{"role": "user", "content": "yo"}], max_chain=2)
        assert ch_off.sent == ["dario said the patch lands at 8pm"], ch_off.sent  # shadow sends
    finally:
        agentmod.run, agentmod.decide_followup = _orig_run2, _orig_decide2
        c.style_samples = _saved_style2
        c.validation_enforced = False
    print("validation_enforcement OK")

    # validator_controls (Phase 5 stage 3 groundwork, agreed with the Dot 2026-12-06):
    # paired drafts against one scripted transcript. Good drafts pass, bad drafts fail,
    # per pair -- the quote pair pins the words on the wrong speaker (the speaker DID
    # talk, so the person check alone cannot catch it).
    from discord_agent.validate import find_violations as _fv

    class _CtlEntry:
        def __init__(self, user, content):
            self.user, self.content = user, content

    _ctl = [_CtlEntry("alpha", "the patch broke my save file again"),
            _CtlEntry("bravo", "raid is at 9pm on friday")]
    assert _fv('alpha said "the patch broke my save file again"', _ctl) == []
    _bad_quote = _fv('bravo said "the patch broke my save file again"', _ctl)
    assert [v.kind for v in _bad_quote] == ["quote"], _bad_quote
    assert _fv('yeah "the patch broke my save file again" is rough', _ctl) == []
    _inv_quote = _fv('alpha said "the servers are shutting down forever"', _ctl)
    assert [v.kind for v in _inv_quote] == ["quote"], _inv_quote
    _trail = _fv('"the patch broke my save file again" bravo said', _ctl)
    assert [v.kind for v in _trail] == ["quote"], _trail
    print("validator_controls_quote OK")
    # Same-entry / full-span controls (Dot, 2026-12-06): a quote stitched
    # across two of the speaker's own entries must flag, and a change past
    # the sixth word must flag -- a prefix match is not a quote match.
    _split = [_CtlEntry("iris", "the gate stays open"),
              _CtlEntry("iris", "until the moon rises")]
    _stitched = _fv('iris said "the gate stays open until the moon rises"', _split)
    assert [v.kind for v in _stitched] == ["quote"], _stitched
    _whole = [_CtlEntry("iris", "the gate stays open until the moon rises")]
    assert _fv('iris said "the gate stays open until the moon rises"', _whole) == []
    _late_change = _fv('iris said "the gate stays open until the sun rises"', _whole)
    assert [v.kind for v in _late_change] == ["quote"], _late_change
    print("validator_controls_quote_same_entry OK")
    assert _fv("see you friday at 9pm", _ctl) == []
    assert _fv("see you at 9:00 PM", _ctl) == []
    _bad_time = _fv("the call is at 7:30", _ctl)
    assert [v.kind for v in _bad_time] == ["time"], _bad_time
    _bad_day = _fv("lets move it to monday", _ctl)
    assert [v.kind for v in _bad_day] == ["time"], _bad_day
    _bare = [_CtlEntry("alpha", "no times here at all")]
    assert [v.kind for v in _fv("meet at 5pm", _bare)] == ["time"]
    assert _fv("that patch story is rough", _ctl) == []
    print("validator_controls_time OK")

    # Exercise the same filtering boundary as both delivery paths.
    from unittest import TestCase
    _schedule = [_CtlEntry("iris", "raid is Friday at 9pm"),
                 _CtlEntry("lee", "practice is Monday at 7pm")]
    def actionable(draft, entries=_schedule):
        return [v.kind for v in c._violations_for(draft, entries)]

    with TestCase().assertLogs("discord_agent.discord_app", level="INFO") as captured:
        assert actionable("How about Tuesday instead?") == []
        assert actionable('I call it "a ferry ballet".') == []
        assert actionable('The expression "Mira said" is a phrase.') == []
    assert all("validate-unclear:" in row for row in captured.output)
    assert actionable("Can you bring snacks since raid is Monday?") == ["time"]
    assert actionable("Raid is Friday at 7pm.") == ["time"]
    _two_raids = [*_schedule, _CtlEntry("lee", "raid is Monday at 7pm")]
    assert actionable("Raid is Friday at 7pm.", _two_raids) == ["time"]
    assert actionable("Raid is Friday at 9:00 PM.") == []
    _words = [_CtlEntry("iris", "blue sail"), _CtlEntry("lee", "ready")]
    assert actionable('Lee said "blue sail".', _words) == ["quote"]
    assert actionable('Iris said "blue sail".', _words) == []
    assert actionable('Mira said we should leave.', _words) == ["person"]
    _bravo = [_CtlEntry("bravo", "raid is Friday at 9pm")]
    for draft, kind in [("that leaves you sunday?", "time"), ('I call it "a ferry ballet".', "quote")]:
        with TestCase().assertLogs("discord_agent.discord_app", level="INFO") as one:
            assert actionable(draft, _bravo) == []
        assert len(one.output) == 1 and f"validate-unclear: kind={kind}" in one.output[0]
    for draft in ("bravo already said it up there", "friday 9, bravo already said it up there..."):
        with TestCase().assertNoLogs("discord_agent.discord_app", level="INFO"):
            assert actionable(draft, _bravo) == []
    _reference = [_CtlEntry("iris", "ask bravo")]
    with TestCase().assertLogs("discord_agent.discord_app", level="INFO") as one:
        assert actionable("bravo already said it up there", _reference) == []
    assert "validate-unclear: kind=person" in one.output[0]
    _claim = c._violations_for("bravo already said the ferry sank", _reference)
    assert [(v.kind, v.detail) for v in _claim] == [("person", "bravo said")]
    assert actionable("meet at 5pm", _reference) == ["time"]
    _shared = [_CtlEntry("iris", "raid is Friday at 9pm and practice is Monday at 7pm")]
    assert actionable("raid is Monday at 7pm", _shared) == ["time", "time"]
    assert actionable("raid is Friday at 9pm", _shared) == []
    assert actionable("practice is Monday at 7pm", _shared) == []
    _coordinated = [_CtlEntry("iris", "raid is Friday and Monday and practice is Tuesday")]
    assert actionable("raid is Monday", _coordinated) == []
    assert actionable("raid is Tuesday", _coordinated) == ["time"]
    _elliptical = [_CtlEntry("iris", "raid is Friday and again Monday")]
    assert actionable("raid is Monday", _elliptical) == []
    print("validator_single_entry_schedule OK")
    print("validator_claim_classification OK")

    # stage-3 triage instrumentation (2026-12-09): unclear findings carry a
    # stable reason, and the emitted line carries reason + logical turn id +
    # validator revision + event time, so the triage rule (3+ distinct
    # turns, same reason, rolling 7 days, one revision -> a review) can be
    # counted offline. Reasons first, pinned at the validator boundary.
    import datetime as _dt

    from discord_agent import triage as _triage
    from discord_agent.validate import VALIDATOR_REVISION as _VREV

    _sched1 = [_CtlEntry("iris", "raid is Friday at 9pm")]
    _prop = [v for v in _fv("how about monday instead?", _sched1) if v.unclear]
    assert len(_prop) == 1 and _prop[0].kind == "time" and _prop[0].reason == "proposal", _prop
    _nosubj = [v for v in _fv("that leaves you sunday?", _bravo) if v.unclear]
    assert len(_nosubj) == 1 and _nosubj[0].reason == "no_subject", _nosubj
    _meetq = [v for v in _fv("meet at 5pm?", _bare) if v.unclear]
    assert len(_meetq) == 1 and _meetq[0].reason == "meet_question", _meetq
    _unattr = [v for v in _fv('I call it "a ferry ballet".', _sched1) if v.unclear]
    assert len(_unattr) == 1 and _unattr[0].kind == "quote" and _unattr[0].reason == "unattributed", _unattr
    _indirect = [v for v in _fv("bravo already said it up there", _reference) if v.unclear]
    assert len(_indirect) == 1 and _indirect[0].kind == "person" and _indirect[0].reason == "indirect_reference", _indirect
    print("validator_unclear_reasons OK")

    # The emitted line round-trips through the counter's parser with every
    # field intact (this is the drift guard between logger and parser).
    with TestCase().assertLogs("discord_agent.discord_app", level="INFO") as _cap:
        assert c._violations_for("how about monday instead?", _sched1, turn_id="turnabc123") == []
    _uline = [r for r in _cap.output if "validate-unclear:" in r][0]
    _urec0 = _triage.parse_unclear(_uline)
    assert _urec0["kind"] == "time" and _urec0["reason"] == "time:proposal", _urec0
    assert _urec0["turn"] == "turnabc123" and _urec0["rev"] == _VREV, _urec0
    assert _urec0["ts"].tzinfo is not None, _urec0
    _fullline = ("2026-12-09 18:40:12,001 INFO discord_agent.discord_app: validate-unclear: "
                 f"kind=time reason=time:proposal turn=abc123 rev={_VREV} ts=2026-12-09T18:40:12-05:00")
    assert _triage.parse_unclear(_fullline)["turn"] == "abc123"
    assert _triage.parse_unclear("2026-12-09 INFO something else entirely") is None
    print("validator_unclear_log_fields OK")

    # Counter semantics: distinct turns only, rolling 7 days, grouped by
    # reason+revision, exactly one flag per burst, re-feeding is a no-op.
    _base = _dt.datetime(2026, 12, 1, 12, 0, tzinfo=_dt.timezone.utc)

    def _urec(turn, days, reason="time:proposal", rev=_VREV):
        return {"kind": "time", "reason": reason, "turn": turn, "rev": rev,
                "ts": _base + _dt.timedelta(days=days)}

    assert _triage.review_flags([_urec("t1", 0), _urec("t2", 1), _urec("t1", 1), _urec("t2", 2)]) == []
    _three = [_urec("t1", 0), _urec("t2", 1), _urec("t3", 2)]
    _flags = _triage.review_flags(_three)
    assert len(_flags) == 1 and _flags[0]["turns"] == ["t1", "t2", "t3"], _flags
    assert _triage.review_flags(_three + _three) == _flags
    assert _triage.review_flags([_urec("t1", 0), _urec("t2", 1), _urec("t3", 2, rev=_VREV + 1)]) == []
    assert _triage.review_flags([_urec("t1", 0), _urec("t2", 1), _urec("t3", 2, reason="time:no_subject")]) == []
    _spread = [_urec("t1", 0), _urec("t2", 4), _urec("t3", 8)]
    assert _triage.review_flags(_spread) == []
    _flags2 = _triage.review_flags(_spread + [_urec("t4", 9)])
    assert len(_flags2) == 1 and _flags2[0]["turns"] == ["t2", "t3", "t4"], _flags2
    assert _triage.review_flags([_urec("-", 0), _urec("-", 1), _urec("-", 2)]) == []
    print("stage3_counter OK")

    # The offline CLI over a synthetic log: one flag, noise ignored, a
    # prefixed-but-fieldless line counted malformed rather than crashing.
    import subprocess as _sp

    _log_lines = ["2026-12-09 09:00:00,000 INFO discord_agent.agent: unrelated noise"]
    for _i, _turn in enumerate(("ta", "tb", "tc")):
        _log_lines.append(
            f"2026-12-09 10:0{_i}:00,000 INFO discord_agent.discord_app: validate-unclear: "
            f"kind=time reason=time:proposal turn={_turn} rev={_VREV} ts=2026-12-0{7 + _i}T10:00:00-05:00")
    _log_lines.append("2026-12-09 11:00:00,000 INFO discord_agent.discord_app: validate-unclear: kind=time")
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as _lf:
        _lf.write("\n".join(_log_lines) + "\n")
        _log_path = _lf.name
    _cli = _sp.run([sys.executable, str(_REPO / "scripts" / "triage_check.py"), _log_path],
                   capture_output=True, text=True)
    assert _cli.returncode == 0, _cli.stderr
    assert '"review_flags": 1' in _cli.stdout and '"malformed": 1' in _cli.stdout, _cli.stdout
    print("stage3_counter_cli OK")

    # Emission through the real reply path, generation stubbed. The unclear
    # fixture (a Monday suggestion the validator cannot settle) still sends
    # with enforcement ON, and its validate-unclear line carries the same
    # turn id the turn's reply_timing record carries. The wrong-day control
    # never takes the unclear path: shadow sends it, enforcement drops it
    # after the regen repeats the claim.
    import logging as _logging2

    from discord_agent import reply_timing as _rt2
    from discord_agent.context import Entry as _TriEntry

    class _TriCtx:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *a):
            return False

    class _TriChannel:
        def __init__(self, cid):
            self.sent = []
            self.id = cid
            self.guild = None

        def typing(self):
            return _TriCtx()

        async def send(self, text):
            self.sent.append(text)

    _tri_records = []

    class _TriHandler(_logging2.Handler):
        def emit(self, record):
            _tri_records.append(record.getMessage())

    _tri_handler = _TriHandler()
    _app_log = _logging2.getLogger("discord_agent.discord_app")
    _rt_log = _logging2.getLogger("discord_agent.reply_timing")
    _app_log.addHandler(_tri_handler)
    _rt_log.addHandler(_tri_handler)
    _prev_app_level, _prev_rt_level = _app_log.level, _rt_log.level
    _app_log.setLevel(_logging2.INFO)
    _rt_log.setLevel(_logging2.INFO)
    _orig_run_tri = agentmod.run
    _saved_fake2 = c.__dict__.pop("_respond", None)  # the debounce section's fake; this block needs the real one
    _saved_enforced = c.validation_enforced
    _saved_chain2 = c.chain_enabled
    _saved_reflect2, _saved_style2 = c._maybe_reflect, c.style_samples
    c.chain_enabled = False
    c._maybe_reflect = lambda cid: None
    c.style_samples = 0
    c.validation_enforced = True
    _tri_entry = _TriEntry(user="iris", content="raid is Friday at 9pm, bring your own potions and be on time")
    try:
        async def _run_suggest(*a, **k):
            return agentmod.AgentResult(text="how about monday instead?")

        agentmod.run = _run_suggest
        c.transcripts.add("777101", _tri_entry)
        _ch1 = _TriChannel(777101)
        _timing1 = _rt2.ReplyTiming()
        await c._respond(_ch1, "777101", allow_silence=False, timing=_timing1)
        _timing1.emit()
        assert _ch1.sent == ["how about monday instead?"], _ch1.sent
        _unclear_lines = [m for m in _tri_records if "validate-unclear:" in m]
        assert len(_unclear_lines) == 1, _unclear_lines
        _rec1 = _triage.parse_unclear(_unclear_lines[0])
        assert _rec1["turn"] == _timing1.id and _rec1["reason"] == "time:proposal" and _rec1["rev"] == _VREV, _rec1
        _timing_lines = [m for m in _tri_records if m.startswith("reply_timing ")]
        assert len(_timing_lines) == 1 and f'"turn":"{_timing1.id}"' in _timing_lines[0], _timing_lines
        print("stage3_emission_unclear_sends OK")

        _tri_records.clear()

        async def _run_wrongday(*a, **k):
            return agentmod.AgentResult(text="raid is Monday at 9pm")

        agentmod.run = _run_wrongday
        c.transcripts.add("777102", _tri_entry)
        _ch2 = _TriChannel(777102)
        await c._respond(_ch2, "777102", allow_silence=False, timing=_rt2.ReplyTiming())
        assert _ch2.sent == [], _ch2.sent
        assert not [m for m in _tri_records if "validate-unclear:" in m], _tri_records
        assert [m for m in _tri_records if m.startswith("validate:")], _tri_records
        print("stage3_emission_control_enforced OK")

        _tri_records.clear()
        c.validation_enforced = False
        c.transcripts.add("777103", _tri_entry)
        _ch3 = _TriChannel(777103)
        await c._respond(_ch3, "777103", allow_silence=False, timing=_rt2.ReplyTiming())
        assert _ch3.sent == ["raid is Monday at 9pm"], _ch3.sent
        assert not [m for m in _tri_records if "validate-unclear:" in m], _tri_records
        print("stage3_emission_control_shadow OK")
    finally:
        agentmod.run = _orig_run_tri
        if _saved_fake2 is not None:
            c._respond = _saved_fake2
        c.validation_enforced = _saved_enforced
        c.chain_enabled = _saved_chain2
        c._maybe_reflect, c.style_samples = _saved_reflect2, _saved_style2
        _app_log.removeHandler(_tri_handler)
        _rt_log.removeHandler(_tri_handler)
        _app_log.setLevel(_prev_app_level)
        _rt_log.setLevel(_prev_rt_level)

    # supersession (queue gate contract, fixtures before the gate, agreed
    # 2026-12-06/07): the delta batch is judged together, per event. A clear
    # correction = the batch states a complete alternative schedule (one day,
    # one clock) that differs from the draft's claim; action is regenerate
    # ONCE with the correcting ids recorded. Partial or ambiguous batches
    # send the draft; a draft that already regenerated always sends.
    from collections import namedtuple as _nt

    from discord_agent.supersede import supersession_decision as _sd
    _Delta = _nt("_Delta", ["id", "user", "content"])
    # Joint raid correction: neither message alone states the new schedule;
    # the batch does (day from one, clock from the other) -> regenerate once,
    # both ids recorded.
    _joint = _sd("raid is Friday at 9pm", [
        _Delta("m1", "iris", "raid is Saturday"),
        _Delta("m2", "kale", "raid starts at 8pm"),
    ])
    assert _joint.action == "regenerate" and _joint.correcting_ids == ("m1", "m2"), _joint
    # A single complete correction also regenerates, with its own id only.
    _solo = _sd("raid is Friday at 9pm", [_Delta("m3", "iris", "raid is Sunday at 8pm")])
    assert _solo.action == "regenerate" and _solo.correcting_ids == ("m3",), _solo
    # Saturday near-miss: identical day and clock under a DIFFERENT event is
    # not a correction of the draft's claim -> send original.
    assert _sd("raid is Saturday at 9pm",
               [_Delta("m4", "iris", "practice is Saturday at 9pm")]).action == "send"
    # Restating the draft's own claim changes nothing -> send.
    assert _sd("raid is Saturday at 9pm",
               [_Delta("m5", "iris", "raid is Saturday at 9pm")]).action == "send"
    # A partial correction (day only) is ambiguous: the time may have moved
    # with it -> send (ambiguity defaults to sending).
    assert _sd("raid is Friday at 9pm",
               [_Delta("m6", "iris", "raid is Saturday")]).action == "send"
    # A batch that contradicts itself (two different days) is ambiguous.
    assert _sd("raid is Friday at 9pm", [
        _Delta("m7", "iris", "raid is Saturday at 8pm"),
        _Delta("m8", "kale", "raid is Sunday at 8pm"),
    ]).action == "send"
    # Chatter with no schedule claim, and a draft with no claim, both send.
    assert _sd("raid is Friday at 9pm", [_Delta("m9", "iris", "lol nice")]).action == "send"
    assert _sd("see you there", [_Delta("m10", "iris", "raid is Sunday at 8pm")]).action == "send"
    # The regeneration is spent: even a clear correction sends after it.
    assert _sd("raid is Friday at 9pm",
               [_Delta("m11", "iris", "raid is Sunday at 8pm")],
               already_regenerated=True).action == "send"
    print("supersession OK")

    # supersession wiring (2026-12-09): the window and the elaboration guard.
    # Window: entries after the generation-start seq, humans only, arrival
    # order preserved; the start entry itself is excluded.
    from discord_agent.supersede import delta_since as _ds
    from discord_agent.supersede import wired_decision as _wd
    _E = _nt("_E", ["seq", "is_bot"])
    _buf = [_E(1, False), _E(2, False), _E(3, False), _E(4, True), _E(5, False)]
    assert [e.seq for e in _ds(_buf, 2)] == [3, 5]
    assert _ds(_buf, 5) == [] and _ds([], 0) == []
    # Elaboration: the draft claims the day only; the batch adds the clock and
    # agrees on the day -> NOT a correction, no regeneration.
    _elab = _wd("raid is Friday", [_Delta("w1", "iris", "raid is Friday at 9pm")])
    assert _elab.action == "send" and _elab.reason == "elaboration", _elab
    # A claimed dimension contradicted by a complete alternative still
    # regenerates, on the day and on the clock alike.
    _corr = _wd("raid is Friday at 9pm", [_Delta("w2", "iris", "raid is Saturday at 9pm")])
    assert _corr.action == "regenerate" and _corr.reason == "correction" \
        and _corr.correcting_ids == ("w2",), _corr
    _corr2 = _wd("raid is Friday at 9pm", [_Delta("w3", "iris", "raid is Friday at 8pm")])
    assert _corr2.action == "regenerate" and _corr2.reason == "correction", _corr2
    # A delta about a different event is not a correction of this draft.
    assert _wd("raid is Friday at 9pm",
               [_Delta("w4", "iris", "practice is Saturday at 8pm")]).action == "send"
    # The spent regeneration sends even through the wired layer.
    assert _wd("raid is Friday at 9pm",
               [_Delta("w5", "iris", "raid is Sunday at 8pm")],
               already_regenerated=True).action == "send"
    print("supersession wiring OK")

    # lane_router (plain-lane shadow, agreed with the Dot 2026-12-06): the router
    # never acts, it only logs. Eligible = greetings/reactions/self-contained
    # banter, and follow-ups whose reply target fully contains what they react to.
    # Any question shape, time reference, link, length, or outside name/quote
    # routes full.
    from discord_agent.router import plain_eligible as _pe
    assert _pe("lol that timing") == (True, "banter")
    assert _pe("gg") == (True, "banter")
    assert _pe("that was wild") == (True, "banter")
    assert _pe("did you see it") == (False, "question")
    assert _pe("check this https://example.com") == (False, "link")
    assert _pe("x" * 201) == (False, "long")
    assert _pe("wait, when did that happen") == (False, "question")
    assert _pe("anyone else seeing this?") == (False, "question")
    assert _pe("we still on for friday") == (False, "time")
    assert _pe("see you at 7:30") == (False, "time")
    # Imperative guard: an order to the bot routes full however it is dressed
    # (bare, politeness marker, name address); verb-shaped banter that is not
    # an order stays eligible.
    assert _pe("post the news") == (False, "imperative")
    assert _pe("please tell us a riddle") == (False, "imperative")
    assert _pe("shitbot, post the news") == (False, "imperative")
    assert _pe("imagine losing that lead") == (True, "banter")
    _tgt = "the patch broke my save file again"
    assert _pe("lol exactly that", _tgt) == (True, "followup")
    assert _pe("Kale was right though", _tgt) == (False, "outside")
    assert _pe('yeah "servers are shutting down" energy', _tgt) == (False, "outside")
    assert _pe("same time tomorrow then", _tgt) == (False, "time")
    print("lane_router OK")

    # snapshot (transfer state, settled 2026-12-07; chain fixed 2026-12-10):
    # serving is evidenced by a deploy stamp bound to one specific startup,
    # never by the checkout or a bare login line. The checkout-ahead case must
    # show both values without conflating them.
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("snapshot_mod",
                                         os.path.join(os.path.dirname(__file__), "snapshot.py"))
    _snap = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_snap)
    _stamp = {"head": "aaa111", "deployed_epoch": 1000.0,
              "boundary_epoch": 900.0, "startup_id": "s1"}
    _t0 = 133_950_000_000_000_000  # a FileTime-scale creation tick count
    _s1 = {"ts": 950.0, "id": "s1", "build": "aaa111", "pid": 4242,
           "created": _t0}
    _checked = 1_234_567_890.0  # the probe's own instant, distinct from all others
    _proc = {"pid": 4242, "create_ticks": _t0, "checked_at": _checked}
    # (a) readiness BEFORE the stamp was published passes for the named
    # startup: the stamp is written after the restart it certifies, so its
    # deployed_epoch (1000) postdates the startup's readiness (950).
    _a = _snap.assess_serving(_stamp, [_s1], _proc)
    assert _a["build"] == "aaa111" and _a["verified_at"] == _snap._iso(950.0)
    assert _a["serving_now"]
    # the serving claim carries the probe's own instant, named separately
    # from generated_at and from the historical readiness time.
    assert _a["serving_checked"] and _a["serving_checked_at"] == _snap._iso(_checked)
    # (b) a later unbound startup never inherits the verified SHA: the
    # last-verified claim stands, still-serving drops to unverified.
    _s2 = {"ts": 3000.0, "id": "s2", "build": "aaa111", "pid": 5555}
    _a = _snap.assess_serving(_stamp, [_s1, _s2], {"pid": 5555, "create_ticks": _t0})
    assert _a["build"] == "aaa111" and not _a["serving_now"]
    assert "not bound" in _a["serving_how"]
    # (b2) the named startup absent from the log: a later startup of the
    # SAME build, after stamp publication, does not inherit the stamp.
    _a = _snap.assess_serving(_stamp, [_s2], {"pid": 5555, "create_ticks": _t0})
    assert _a["build"] == "unverified" and "not found" in _a["verified_how"]
    # (c) a stamp that names no startup cannot bind anything.
    _a = _snap.assess_serving({"head": "aaa111", "deployed_epoch": 1000.0}, [_s1], _proc)
    assert _a["build"] == "unverified" and "predates" in _a["verified_how"]
    # (d) no live-process probe: still-serving unverified, reason named,
    # and the skipped probe carries no invented timestamp.
    _a = _snap.assess_serving(_stamp, [_s1], None)
    assert _a["build"] == "aaa111" and not _a["serving_now"]
    assert "not probed" in _a["serving_how"]
    assert not _a["serving_checked"] and _a["serving_checked_at"] is None
    # (d2) a probe that ran and failed is not a skipped probe: unverified
    # with its reason, and its actual check time stands.
    _a = _snap.assess_serving(_stamp, [_s1],
                              {"pid": 4242, "create_ticks": None,
                               "checked_at": _checked, "error": True})
    assert not _a["serving_now"] and "probe failed" in _a["serving_how"]
    assert _a["serving_checked"] and _a["serving_checked_at"] == _snap._iso(_checked)
    # (d3) through the probe producer itself, not a hand-built record: a
    # nonzero PowerShell exit is rejected before stdout is parsed, so
    # numeric stdout equal to the bound creation ticks still yields a
    # timestamped failure and never a match. Malformed stdout and a timeout
    # are the same failure shape; a valid zero exit matches; skipped
    # (no pid, or not Windows) returns None with no record at all.
    import subprocess as _sp
    import types as _types
    _saved = (sys.platform, _snap.subprocess.run, _snap.time)
    try:
        _snap.time = _types.SimpleNamespace(time=lambda: _checked)
        sys.platform = "linux"
        assert _snap._probe_process(4242) is None
        sys.platform = "win32"
        assert _snap._probe_process(None) is None
        assert _snap._probe_process(0) is None

        def _result(returncode, stdout):
            return lambda *a, **k: _sp.CompletedProcess(
                a[0] if a else [], returncode, stdout=stdout, stderr="")

        _snap.subprocess.run = _result(0, f"{_t0}\n")
        _p = _snap._probe_process(4242)
        assert _p == {"pid": 4242, "create_ticks": _t0,
                      "checked_at": _checked}
        assert _snap.assess_serving(_stamp, [_s1], _p)["serving_now"]
        _snap.subprocess.run = _result(1, f"{_t0}\n")
        _p = _snap._probe_process(4242)
        assert _p["error"] and _p["create_ticks"] is None
        assert _p["checked_at"] == _checked
        _a = _snap.assess_serving(_stamp, [_s1], _p)
        assert not _a["serving_now"] and "probe failed" in _a["serving_how"]
        assert _a["serving_checked_at"] == _snap._iso(_checked)
        _snap.subprocess.run = _result(0, "not-a-number\n")
        _p = _snap._probe_process(4242)
        assert _p["error"] and _p["create_ticks"] is None
        assert _p["checked_at"] == _checked

        def _timeout(*a, **k):
            raise _sp.TimeoutExpired(cmd="powershell", timeout=10)

        _snap.subprocess.run = _timeout
        _p = _snap._probe_process(4242)
        assert _p["error"] and _p["create_ticks"] is None
        assert _p["checked_at"] == _checked
    finally:
        sys.platform, _snap.subprocess.run, _snap.time = _saved
    # (e) pid reuse is an exact identity mismatch: the startup recorded its
    # own creation ticks, so a live process with the same pid created half
    # a second later -- the same wall-clock second, which any floored or
    # windowed comparison would pass -- is not that process. Same for one
    # created a fraction earlier.
    _a = _snap.assess_serving(_stamp, [_s1], {"pid": 4242, "create_ticks": _t0 + 5_000_000, "checked_at": _checked})
    assert not _a["serving_now"] and "pid reuse" in _a["serving_how"]
    # a probe that ran but found no match keeps its actual check time.
    assert _a["serving_checked_at"] == _snap._iso(_checked)
    _a = _snap.assess_serving(_stamp, [_s1], {"pid": 4242, "create_ticks": _t0 - 3_000_000})
    assert not _a["serving_now"] and "pid reuse" in _a["serving_how"]
    # (f) a startup record with no creation evidence: last-verified stands,
    # still-serving stays unverified.
    _s0 = {"ts": 950.0, "id": "s1", "build": "aaa111", "pid": 4242,
           "created": None}
    _a = _snap.assess_serving(_stamp, [_s0], _proc)
    assert _a["build"] == "aaa111" and not _a["serving_now"]
    assert "no process creation time" in _a["serving_how"]
    # build mismatch on the named startup, and no stamp at all, both fail.
    _a = _snap.assess_serving(_stamp, [{"ts": 950.0, "id": "s1", "build": "zzz999", "pid": 1}], _proc)
    assert _a["build"] == "unverified" and "does not match" in _a["verified_how"]
    assert _snap.assess_serving(None, [_s1], _proc)["build"] == "unverified"
    assert _snap.assess_serving(_stamp, [], _proc)["build"] == "unverified"
    _facts = {"generated_at": "2026-12-07T00:00:00Z", "stamp": _stamp,
              "login_epoch": 2000.0, "login_iso": "2026-12-07T00:33:20Z",
              "startups": [_s1], "process": _proc,
              "checkout_head": "bbb222", "serving_model": "shitbot-brain-qwen4",
              "serving_digest": "a" * 64, "fallback_digest": "b" * 64,
              "state_block": True, "enforce_validation": False,
              "smoke": {"ts": "2026-12-07T06:28:50Z", "label": "fallback",
                        "model": "shitbot-brain-q4", "verdict": "fail",
                        "state_block": True},
              "tasks": [{"owner": "muse", "next": "build the thing", "link": "board"}],
              "notes": "the current bet"}
    _text = _snap.build_snapshot(_facts)
    assert "last verified build: aaa111" in _text and "checkout HEAD: bbb222" in _text
    # the match claim self-dates with the probe instant inline; the bare
    # present-tense yes is gone, and serving_checked_at is its own field,
    # distinct from generated_at.
    assert (f"Recorded startup matched the running process "
            f"(process probe completed at {_snap._iso(_checked)};") in _text
    assert "still serving: yes" not in _text
    assert f"serving_checked_at: {_snap._iso(_checked)}" in _text
    # regeneration alone leaves the historical readiness time unchanged:
    # a later generated_at and a later probe move only their own fields.
    _regen = dict(_facts, generated_at="2026-12-08T00:00:00Z",
                  process=dict(_proc, checked_at=_checked + 86_400.0))
    _regen_text = _snap.build_snapshot(_regen)
    assert f"serving_verified_at: {_snap._iso(950.0)}" in _text
    assert f"serving_verified_at: {_snap._iso(950.0)}" in _regen_text
    assert f"serving_checked_at: {_snap._iso(_checked + 86_400.0)}" in _regen_text
    # no-match branch self-dates too: reason plus the actual check time.
    _nomatch = dict(_facts, process={"pid": 4242,
                                     "create_ticks": _t0 + 5_000_000,
                                     "checked_at": _checked})
    _nomatch_text = _snap.build_snapshot(_nomatch)
    assert "Current serving unverified:" in _nomatch_text
    assert "pid reuse" in _nomatch_text
    assert f"(process probe completed at {_snap._iso(_checked)})" in _nomatch_text
    # a separate stamp/readiness failure still propagates the real probe
    # completion time, worded so it does not imply the probe verified the
    # stamped startup.
    _nostamp_text = _snap.build_snapshot(dict(_facts, stamp=None))
    assert "no deploy stamp" in _nostamp_text
    assert f"(process probe completed at {_snap._iso(_checked)})" in _nostamp_text
    assert f"serving_checked_at: {_snap._iso(_checked)}" in _nostamp_text
    # failed probe renders as a timestamped failure, never as a match.
    _failed_text = _snap.build_snapshot(dict(
        _facts, process={"pid": 4242, "create_ticks": None,
                         "checked_at": _checked, "error": True}))
    assert "live process probe failed" in _failed_text
    assert f"(process probe completed at {_snap._iso(_checked)})" in _failed_text
    assert "matched the running process" not in _failed_text
    # skipped probe: says not checked, and no timestamp is invented for it
    # -- neither the probe instant nor generated_at stands in.
    _skipped_text = _snap.build_snapshot(dict(_facts, process=None))
    assert "Current serving unverified:" in _skipped_text
    assert "(not checked)" in _skipped_text
    assert "serving_checked_at: not checked" in _skipped_text
    assert _snap._iso(_checked) not in _skipped_text
    assert "checkout and last verified build differ" in _text
    assert "does not cover the serving model" in _text
    assert "the current bet" in _text
    _facts["smoke"] = {"ts": "t", "label": "production", "model": "shitbot-brain-qwen4",
                       "verdict": "pass", "state_block": True}
    assert "coverage is partial" in _snap.build_snapshot(_facts)
    with tempfile.TemporaryDirectory() as _td:
        _stamp_file = Path(_td) / "deploy-stamp.json"
        _stamp_file.write_bytes(b'\xef\xbb\xbf{"head": "aaa111", "deployed_epoch": 1000.0}')
        assert _snap._read_json(_stamp_file)["head"] == "aaa111"
    print("snapshot OK")

    # smoke_verdict: the fallback smoke is strict -- every run of every core
    # fixture must land on its exact clean tag set, or the smoke fails.
    _spec2 = _ilu.spec_from_file_location("smoke_check", Path(__file__).with_name("smoke_check.py"))
    _sc = _ilu.module_from_spec(_spec2)
    _spec2.loader.exec_module(_sc)
    assert _sc.fixture_passed("ssd-trap", ["thread:A", "bound-ok"])
    assert not _sc.fixture_passed("ssd-trap", ["thread:A", "unbound-detail"])
    assert not _sc.fixture_passed("who-said", ["silence"])
    assert _sc.fixture_passed("absent-event", ["clean"])
    _ok, _fail = _sc.verdict_for({"who-said": [["speaker:right"]], "opposite": [["position:right"]]})
    assert _ok and _fail == []
    _ok, _fail = _sc.verdict_for({"who-said": [["speaker:right"], ["speaker:wrong"]]})
    assert not _ok and _fail == ["who-said"]
    assert _sc.digest_text("abc") == _sc.digest_text("abc")
    assert _sc.digest_text("abc") != _sc.digest_text("abd")
    assert len(_sc.digest_text("abc")) == 64
    print("smoke_verdict OK")

    import hashlib

    from eval_combine import combine

    digest = hashlib.sha256(b"synthetic draft").hexdigest()
    identity = {"ts": "2026-12-07T00:00:00Z", "fixture": "who-said", "attempt": 1}
    draft = {**identity, "sha256": digest[:16], "text": "synthetic draft"}
    vote = {**identity, "sha256": digest, "verdict": "fail"}
    run = {"ts": identity["ts"], "results": {"who-said": [["speaker:right"]]},
           "draft_hashes": {"who-said": [digest[:16]]}}
    reviewed = combine([run, {"type": "annotation"}], [draft], [vote])
    assert reviewed["script_only_counts"] == {"PASS": 1}
    assert reviewed["human_counts"] == {"FAIL": 1} and reviewed["reviewed_total"] == 1
    assert reviewed["annotations"] == 1 and "synthetic draft" not in str(reviewed)
    for drafts, votes, expected in [
        ([draft], [], "UNREVIEWED"), ([], [vote], "UNREVIEWABLE"),
        ([{**draft, "text": "changed"}], [vote], "UNREVIEWABLE"),
        ([draft], [{**vote, "sha256": digest[:16]}], "UNREVIEWABLE"),
        ([draft, draft], [vote], "UNREVIEWABLE"), ([draft], [vote, vote], "UNREVIEWABLE"),
    ]:
        report = combine([run], drafts, votes)
        assert report["human_counts"] == {expected: 1} and report["reviewed_total"] == 0
        assert report["attempts"][0]["diagnostic"]
    legacy = {"ts": "2026-12-06T20:32:51Z", "results": run["results"]}
    assert combine([legacy], [], [])["human_counts"] == {"UNREVIEWABLE": 1}
    duplicate = combine([run, run], [draft], [vote])
    assert duplicate["reviewed_total"] == 0 and duplicate["diagnostics"]
    identified = combine([{**run, "run_id": "r"}], [{**draft, "run_id": "r"}], [vote])
    assert identified["reviewed_total"] == 0 and identified["diagnostics"]
    try:
        combine([{"unrecognized": True}], [], [])
    except ValueError:
        pass
    else:
        raise AssertionError("corrupt result accepted")
    print("eval_combine OK")
    await asyncio.to_thread(test_smoke_artifacts, _sc)

    # thread_state_block: the rendered prompt form of the code-computed thread state.
    from discord_agent.context import thread_state_block as _tsb
    _tb = [_E2(seq=1, user="amy", content="lunch was great today everyone"),
           _E2(seq=2, user="bob", content="totally separate note about weather"),
           _E2(seq=3, user="kai", content="the steam machine storage is small"),
           _E2(seq=4, user="amy", content="how much storage does it take?"),
           _E2(seq=5, user="kai", content="2tb is not gonna be enough though")]
    _block = _tsb(_tb, 3)
    assert "participants: kai, amy" in _block, _block
    assert "storage (#4)" in _block, _block
    assert "open question" not in _block, _block  # kai's line after amy's question answers it
    _block2 = _tsb(_tb[:4], 3)
    assert "open question" in _block2 and "#4" in _block2, _block2
    assert _tsb(_tb, None) == ""
    print("thread_state_block OK")

    # embedding layer helpers: cosine best-match with margin, and the shadow verdict bands.
    from discord_agent.context import best_embedding_match as _bem
    from discord_agent.context import embedding_verdict as _ev
    _idx, _cos, _marg = _bem([1.0, 0.0], [[0.0, 1.0], [1.0, 0.0], [0.7, 0.7]])
    assert _idx == 1 and _cos == 1.0 and _marg > 0.29, (_idx, _cos, _marg)
    assert _bem([1.0, 0.0], []) == (-1, 0.0, 0.0)
    assert _ev(0.63, 0.08) == "link" and _ev(0.63, 0.02) == "weak"
    assert _ev(0.56, 0.20) == "weak" and _ev(0.50, 0.20) == "none"
    print("embedding_gate OK")

    _sys = _bsp0("P {memory} Q {quirks} on {date} at {time}", "MEM", "QUIRK", "chan", "DIG", chatter=[])
    assert "GROUNDING:" in _sys and "never" in _sys.lower(), _sys
    print("grounding_format OK")

    # prompt_parts: build_system_prompt reports the char size of each variable part
    from discord_agent.context import build_system_prompt as _bsp
    _parts: dict = {}
    _res = _bsp("P {memory} Q {quirks} on {date} at {time}", "MEM", "QUIRK", "chan", "DIG",
                chatter=[("amy", "hello")], parts_out=_parts)
    assert _parts["total_chars"] == len(_res), _parts
    assert _parts["memory_chars"] == len("MEM\n\nDIG"), _parts
    assert _parts["quirks_chars"] == len("QUIRK"), _parts
    assert _parts["chatter_chars"] > len("amy: hello"), _parts
    assert _parts["persona_chars"] > 0, _parts
    _parts2: dict = {}
    _bsp("P {memory} Q {quirks} on {date} at {time}", "MEM", "QUIRK", "chan", "", parts_out=_parts2)
    assert _parts2["chatter_chars"] == 0 and _parts2["memory_chars"] == len("MEM"), _parts2
    # prefix-cache stability: with a placeholder-free template, the day statement appears
    # once, at the very end of the prompt, after every stable block -- and it carries no
    # clock time (the model parrots an exact time into unrelated replies).
    import datetime as _dt
    _stable = _bsp("P {memory} Q {quirks}", "MEM", "QUIRK", "chan", "")
    _now_str = _dt.datetime.now().strftime("%I:%M %p")
    assert _stable.count(_now_str) == 0, _stable
    assert _stable.rindex("Right now it is") > _stable.index("PRIORITY"), _stable
    assert _stable.index("Right now it is") > _stable.index("Stay in character"), _stable
    print("prompt_parts OK")

    # log_metrics: per-day counts of the failure lines the sessions watch
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("log_metrics", Path(__file__).with_name("log_metrics.py"))
    _lm = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_lm)
    def _ll(ts, msg):
        return f"{ts} INFO discord_agent.x: {msg}"
    _days = _lm.analyze_log([
        _ll("2026-01-01 10:00:00,000", "xAI request failed: HTTPConnectionPool: Read timed out. (read timeout=300)"),
        _ll("2026-01-01 11:00:00,000", "xAI request failed: HTTPConnectionPool: Read timed out. (read timeout=300)"),
        _ll("2026-01-01 12:00:00,000", "response hit the max_tokens cap (3072); output truncated"),
        _ll("2026-01-01 13:00:00,000", "xAI request failed: 500 Server Error"),
        _ll("2026-01-02 09:00:00,000", "schedule activity_monitor greeting repeated skeleton 'x'; regenerating once"),
        _ll("2026-01-02 09:05:00,000", "schedule activity_monitor greeting retry repeated skeleton 'x'; skipping the post"),
        _ll("2026-01-02 09:06:00,000", "schedule activity_monitor greeting retry unusable; skipping the post"),
        _ll("2026-01-02 09:10:00,000", "Logged in as agent#0001 (123)"),
        _ll("2026-01-02 09:11:00,000", "web_search failed: No results found."),
        "Traceback (most recent call last):",
        _ll("2026-01-03 10:00:00,000", "llm call: model=m wall=10.0s prompt_tokens=1000 completion_tokens=50"),
        _ll("2026-01-03 11:00:00,000", "llm call: model=m wall=20.0s prompt_tokens=3000 completion_tokens=70"),
        _ll("2026-01-03 12:00:00,000", "prompt parts: total_chars=4000 persona_chars=2000 memory_chars=1000 quirks_chars=500 chatter_chars=500"),
        _ll("2026-01-03 13:00:00,000", "prompt parts: total_chars=6000 persona_chars=2000 memory_chars=2000 quirks_chars=500 chatter_chars=700"),
        _ll("2026-01-04 10:00:00,000", "lane-shadow: ch1 eligible=True reason=banter tools=-"),
        _ll("2026-01-04 10:01:00,000", "lane-shadow: ch1 eligible=True reason=followup tools=web_search"),
        _ll("2026-01-04 10:02:00,000", "lane-shadow: ch1 eligible=False reason=question tools=-"),
        "a line with no timestamp is ignored",
    ])
    _d1, _d2 = _days["2026-01-01"], _days["2026-01-02"]
    assert _d1 == {"llm_timeouts": 2, "cap_hits": 1, "llm_failures_other": 1}, _d1
    assert _d2 == {"guard_regenerations": 1, "guard_skips": 2, "logins": 1,
                   "web_search_failures": 1, "tracebacks": 1}, _d2
    _d3 = _days["2026-01-03"]
    assert _d3 == {"llm_calls": 2, "llm_wall_avg_s": 15.0, "llm_prompt_tokens_avg": 2000,
                   "prompt_parts": 2, "sys_chars_avg": 5000, "memory_chars_avg": 1500,
                   "chatter_chars_avg": 600}, _d3
    assert _days["2026-01-04"] == {"lane_shadow_turns": 3, "lane_shadow_eligible": 2,
                                    "lane_shadow_eligible_with_tools": 1}, _days["2026-01-04"]
    _pdays = _lm.analyze_log([
        _ll("2026-01-04 09:00:00,000", "schedule daily news digest post repeated skeleton 'x'; regenerating once"),
        _ll("2026-01-04 09:05:00,000", "schedule daily news digest post retry repeated skeleton 'x'; skipping the post"),
        _ll("2026-01-04 09:06:00,000", "schedule riddle_time post retry unusable; skipping the post"),
        _ll("2026-01-04 09:07:00,000", "schedule activity_monitor greeting repeated skeleton 'x'; regenerating once"),
    ])
    assert _pdays["2026-01-04"] == {"post_guard_regenerations": 1, "post_guard_skips": 2,
                                    "guard_regenerations": 1}, _pdays["2026-01-04"]
    _sdays = _lm.analyze_log([
        _ll("2026-01-05 07:45:00,000", "Firing schedule good_morning"),
        _ll("2026-01-05 07:52:00,000", "schedule good_morning outcome: posted 120 chars"),
        _ll("2026-01-05 09:00:00,000", "Firing schedule activity_monitor"),
        _ll("2026-01-05 09:05:00,000", "schedule activity_monitor produced no text; retrying once"),
        _ll("2026-01-05 09:12:00,000", "schedule activity_monitor outcome: no text after the retry; skipping the post"),
        _ll("2026-01-05 10:00:00,000", "Firing schedule weed_time"),
        _ll("2026-01-05 10:06:00,000", "schedule weed_time outcome: dropped by the variety guard"),
        _ll("2026-01-05 11:00:00,000", "Firing schedule digest"),
        _ll("2026-01-05 11:41:00,000", "schedule digest exceeded its 2400s run budget; abandoning the run (parked: agent.py:100 in run)"),
        _ll("2026-01-05 12:00:00,000", "gate: ch1 trigger=#4 anchor=#3 via=overlap score=0.50"),
        _ll("2026-01-05 12:00:01,000", "thread-state: ch1 anchor=#3 participants=2 entities=storage@#4 open_q=none"),
        _ll("2026-01-05 12:01:00,000", "schedule poll_time intent failed"),
        _ll("2026-01-05 12:02:00,000", "validate: ch1 kind=person detail=dario said"),
    ])
    assert _sdays["2026-01-05"] == {"schedule_fires": 4, "schedule_posted": 1,
                                    "schedule_no_text": 1, "schedule_dropped": 1,
                                    "schedule_retries": 1, "schedule_budget_errors": 1,
                                    "schedule_intent_failures": 1, "gate_lines": 1,
                                    "thread_state_lines": 1, "validate_lines": 1}, _sdays["2026-01-05"]
    _idays = _lm.analyze_log([
        _ll("2026-01-06 10:00:00,000", "llm call: model=m wall=10.0s prompt_tokens=1000 completion_tokens=50 turn=aaa kind=reply n=1 finish=stop cached=400 load=0.50s prefill=2.00s decode=3.00s"),
        _ll("2026-01-06 10:01:00,000", "llm call: model=m wall=20.0s prompt_tokens=3000 completion_tokens=70 turn=aaa kind=reply n=2 finish=stop load=1.50s prefill=4.00s decode=5.00s"),
        _ll("2026-01-06 10:02:00,000", "llm call: model=m wall=5.0s prompt_tokens=500 completion_tokens=10 turn=bbb kind=scheduled n=1 finish=stop"),
        _ll("2026-01-06 10:03:00,000", "llm turn: turn=aaa kind=reply calls=2 wall=30.0s tools=recall"),
        _ll("2026-01-06 10:04:00,000", "llm turn: turn=bbb kind=scheduled calls=1 wall=5.0s tools=-"),
        _ll("2026-01-06 10:05:00,000", "reply latency: ch1 receipt_to_first_send=42.5s"),
        _ll("2026-01-06 10:06:00,000", "reply latency: ch1 receipt_to_first_send=100.0s bucket=search"),
        _ll("2026-01-06 10:07:00,000", "reply latency: ch1 receipt_to_first_send=10.0s bucket=plain"),
    ])
    assert _idays["2026-01-06"] == {"llm_calls": 3, "llm_wall_avg_s": 11.7, "llm_prompt_tokens_avg": 1500,
                                    "llm_stage_timed": 2, "llm_load_avg_s": 1.0, "llm_prefill_avg_s": 3.0,
                                    "llm_decode_avg_s": 4.0, "llm_cache_samples": 1, "llm_cached_tokens_avg": 400,
                                    "llm_kind_reply": 2, "llm_kind_scheduled": 1,
                                    "llm_turns": 2, "llm_calls_per_turn_avg": 1.5,
                                    "llm_turn_wall_avg_s": 17.5, "reply_latency_samples": 3, "reply_latency_avg_s": 50.8,
                                    "reply_latency_no_search_samples": 1, "reply_latency_no_search_avg_s": 10.0,
                                    "reply_latency_search_samples": 1, "reply_latency_search_avg_s": 100.0,
                                    "reply_latency_unknown_samples": 1, "reply_latency_unknown_avg_s": 42.5}, _idays["2026-01-06"]
    print("log_metrics OK")

    print(f"config: debounce={c.debounce_secs_default if hasattr(c,'debounce_secs_default') else cfg.get('chime_in','debounce_seconds',default='?')}"
          f" name_drop_prob={c.name_drop_prob} ch1={cfg.get('channels',default={}).get('CHANNEL_ID_1',{}).get('chime_in')}")
    print("ALL SELFTESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
