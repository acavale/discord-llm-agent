"""Freeze a blind smoke packet (v3). Run from scripts/ alongside the pinned fixtures.

Custodian commands (use private input and destination directories, including on Windows):
  batch_packet.py build --drafts D --results S --roster R --bundle B
  batch_packet.py verify --bundle B --sha256 H --roster R --packet-out P
  batch_packet.py reconcile --bundle B --sha256 H --roster R --verdicts V
  batch_packet.py --selftest

Approve R independently, before drawing the packet, and retain its original bytes.
R is a JSON object with cutoff (ISO datetime with offset), publications (run_id to
timezone-aware timestamp at which the operator observed the completed summary),
trials (list), and pending_reviews (list of objects with a unique reference and optional full trial key).
Every trial names run_id, fixture, attempt (positive JSON integer), sha256 (64
lowercase hex), and disposition (blind, prior-review, or excluded). List ALL
published trials for every selected run; other runs are outside this cohort.
A publication observation is an attested upper bound; the producer's ts is a
start time. If evidence by cutoff is unavailable, abstain. Late selections
abort the entire build. Record missing/unproven review identities individually
in pending_reviews. Include all four key fields if independently known but source
coverage is unavailable; a pending row cannot yield a verdict or enter either tally.
Never infer an identity by label, night, order or similarity.

Every prior-review trial and every pending reference is a reconciliation row.
Mark known exposed trials individually, including earlier separately reviewed
smokes. Keep an unidentified review in pending_reviews until an independently
approved new roster and digest-bound verdict can identify it. V is cohort-only
JSONL with run_id, fixture, attempt, sha256, verdict (pass/fail). Retain frozen
sidecar and printed hashes for reproducibility. An invalid trial key or out-of-cohort
sidecar row withholds all human tallies; each requested row remains visible. Missing
or duplicated verdicts with valid coordinates affect just that trial. Diagnostics
and reviews are sealed.

B is a private, unencrypted ZIP with the exact captured journals, roster, ordered
join, manifest and packet. Keep receipt H separately at publication. Verify reads
B and independent R, never the live journals. Release only P to the blind reader.
Both outputs are published without replacement on a filesystem supporting hard
links. Use operator-only directory ACLs; SHA-256 identifies bytes, not approvers.
"""
import argparse
import hashlib
import io
import json
import os
import re
import secrets
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import quality_check as qc
from eval_combine import complete_manifest
from smoke_markers import FIXTURES, SCHEMA_VERSION, digest_text, fixture_passed, journal

PROMPTS = {name: [f"{speaker}: {text}" for speaker, text in lines]
           for name, lines, _ in qc.ATTRIBUTION + qc.FABRICATION}
KEY = ("run_id", "fixture", "attempt", "sha256")
PARTS = {"drafts.jsonl", "results.jsonl", "roster.json", "join.json", "manifest.json", "packet.md"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def unique(pairs):
    obj = {}
    for field, value in pairs:
        require(field not in obj, "duplicate JSON field")
        obj[field] = value
    return obj


def decode(raw):
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique)


def rows(raw, source):
    for _, row in journal(io.BytesIO(raw), source, recoverable=True):
        require(row is not None, f"{source}: incomplete final record")
        yield row


def timestamp(text):
    require(isinstance(text, str), "expected timezone-aware timestamp")
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    require(dt.utcoffset() is not None, "timestamp lacks timezone")
    return dt


def valid_id(value):
    return isinstance(value, str) and bool(value.strip())


def key(row):
    require(isinstance(row, dict), "expected trial object")
    require(valid_id(row.get("run_id")) and row.get("fixture") in FIXTURES,
            "invalid run or fixture")
    attempt = row.get("attempt")
    require(type(attempt) is int and attempt > 0, "invalid attempt")
    digest = row.get("sha256")
    require(isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest),
            "expected full lowercase SHA-256")
    return tuple(row[k] for k in KEY)


def hardened(row):
    return type(row.get("schema_version")) is int and row["schema_version"] == SCHEMA_VERSION


def collect(files):
    require(set(PROMPTS) == FIXTURES, "fixture prompts differ from smoke schema")
    roster = decode(files["roster.json"])
    require(isinstance(roster, dict) and set(roster) == {
        "cutoff", "publications", "trials", "pending_reviews"}, "invalid approved roster fields")
    cutoff = timestamp(roster["cutoff"])
    publications = roster["publications"]
    require(isinstance(publications, dict), "invalid publications")
    observed = {}
    for run, when in publications.items():
        require(valid_id(run), "invalid publication run")
        observed[run] = timestamp(when)
        require(observed[run] <= cutoff, "selected publication after cutoff")
    pending = roster["pending_reviews"]
    require(isinstance(pending, list), "invalid pending reviews")
    references, pending_coords = set(), set()
    for item in pending:
        require(isinstance(item, dict) and valid_id(item.get("reference"))
                and item["reference"] not in references, "invalid or duplicate pending reference")
        references.add(item["reference"])
        if set(item) != {"reference"}:
            require(set(item) == {*KEY, "reference"}, "pending trial requires a full key")
            k = key(item)
            require(k[0] not in observed and k[:3] not in pending_coords,
                    "pending trial duplicates a selected run or pending identity")
            pending_coords.add(k[:3])
    approved = {}
    coordinates = set()
    require(isinstance(roster["trials"], list), "invalid trials")
    for row in roster["trials"]:
        k = key(row)
        require(set(row) == {*KEY, "disposition"}, "unexpected roster trial fields")
        require(k[:3] not in coordinates, "duplicate approved trial coordinates")
        coordinates.add(k[:3])
        require(row["disposition"] in ("blind", "prior-review", "excluded"), "invalid disposition")
        approved[k] = row["disposition"]
    require(set(observed) == {k[0] for k in approved}, "approved runs and trials disagree")
    require(approved or pending, "empty review cohort")

    summaries = {}
    for row in rows(files["results.jsonl"], "results"):
        run = row.get("run_id")
        if "results" not in row and "schema_version" not in row:
            continue
        if run is None and "schema_version" not in row:
            continue  # legacy summary, outside the hardened cohort
        require(valid_id(run) and run not in summaries, "invalid or duplicate summary run ID")
        summaries[run] = row
    evidence = {}
    for run, seen_at in observed.items():
        row = summaries.get(run)
        require(row is not None and hardened(row) and complete_manifest(row),
                "missing or incomplete hardened summary")
        require(timestamp(row.get("ts")) <= seen_at, "run started after publication observation")
        if "published_at" in row:
            require(timestamp(row["ts"]) <= timestamp(row["published_at"]) <= seen_at,
                    "publication contradicts observation")
        for fixture in FIXTURES:
            for i, markers in enumerate(row["results"][fixture]):
                k = (run, fixture, i + 1, row["draft_hashes"][fixture][i])
                require(isinstance(k[3], str) and k in approved, "published trial differs from roster")
                require(isinstance(markers, list) and all(isinstance(x, str) for x in markers),
                        "invalid published markers")
                evidence[k] = {"markers": markers, "marker_pass": fixture_passed(fixture, markers)}
    require(evidence.keys() == approved.keys(), "published trials do not cover exact roster")

    for row in rows(files["drafts.jsonl"], "drafts"):
        if row.get("run_id") not in observed:
            continue
        k = key(row)
        require(hardened(row) and k in evidence, "unpublished or invalid hardened draft")
        require("text" not in evidence[k], "duplicate draft")
        require(row.get("label") == summaries[k[0]].get("label"), "inconsistent draft label")
        draft = row.get("text")
        require(isinstance(draft, str) and digest_text(draft) == k[3], "draft digest mismatch")
        evidence[k]["text"] = draft
    require(all("text" in e for e in evidence.values()), "missing published draft")
    return roster, approved, evidence, summaries


def new_order(approved):
    groups = defaultdict(list)
    used = set()
    for k, disposition in approved.items():
        if disposition == "blind":
            tid = secrets.token_hex(16)
            while tid in used:
                tid = secrets.token_hex(16)
            used.add(tid)
            groups[k[1]].append({"id": tid, **dict(zip(KEY, k))})
    order = []
    for fixture in sorted(groups):
        secrets.SystemRandom().shuffle(groups[fixture])
        order.extend(groups[fixture])
    return order


def render(order, approved, evidence, summaries):
    """Canonical rendering simultaneously verifies trial identity, body, grouping and prompt."""
    expected = {k for k, d in approved.items() if d == "blind"}
    seen, ids = set(), set()
    chunks = []
    previous = ""
    require(isinstance(order, list), "invalid join")
    for row in order:
        k = key(row)
        require(set(row) == {*KEY, "id"} and k in expected and k not in seen, "invalid join trial")
        seen.add(k)
        tid = row["id"]
        require(isinstance(tid, str) and re.fullmatch("[0-9a-f]{32}", tid)
                and tid not in ids, "invalid or duplicate opaque ID")
        ids.add(tid)
        fixture = k[1]
        require(fixture >= previous, "ungrouped join")
        if fixture != previous:
            chunks.append(f"## {fixture}\n")
            previous = fixture
        chunks.extend([f"### trial {tid}", "PROMPT:", *PROMPTS[fixture], "", "DRAFT:", ""])
        # Longer than any tilde sequence in the draft, including after a CR.
        # Markdown readers see the original multiline text as a literal block.
        draft = evidence[k]["text"]
        longest = max((len(s) for s in re.findall(r"~+", draft)), default=0)
        fence = "~" * max(3, longest + 1)
        chunks.extend([fence, draft, fence, ""])
    require(seen == expected, "join omits approved blind trials")
    packet = "\n".join(chunks)
    for run in {k[0] for k in approved}:
        require(run not in packet, "run identity occurs in packet")
        label = summaries[run].get("label")
        if valid_id(label):
            require(label not in packet, "source label occurs in packet")
    return packet.encode()


def publish(path, data):
    """Atomic create-only publication; temporary and target share a filesystem."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        stage = Path(f.name)
    try:
        with stage.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.link(stage, path)
    finally:
        stage.unlink()


def manifest(files, order):
    return {"format": 3, "trials": len(order),
            "per_fixture": dict(Counter(row["fixture"] for row in order)),
            "sha256": {name: sha(data) for name, data in files.items() if name != "manifest.json"}}


def build(drafts, results, roster_path, bundle):
    # Capture results first: publisher commits drafts before announcing a run.
    files = {"results.jsonl": results.read_bytes(), "drafts.jsonl": drafts.read_bytes(),
             "roster.json": roster_path.read_bytes()}
    _, approved, evidence, summaries = collect(files)
    order = new_order(approved)
    files["join.json"] = encode(order)
    files["packet.md"] = render(order, approved, evidence, summaries)
    files["manifest.json"] = encode(manifest(files, order))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    data = buf.getvalue()
    publish(bundle, data)
    return {"sha256": sha(data), "blind_trials": len(order)}


def verified(bundle, receipt, roster_path):
    data = bundle.read_bytes()
    require(sha(data) == receipt, "sealed bundle receipt mismatch")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        require(sorted(z.namelist()) == sorted(PARTS), "missing, extra or duplicate bundle member")
        files = {name: z.read(name) for name in PARTS}
    require(files["roster.json"] == roster_path.read_bytes(), "independent roster differs")
    roster, approved, evidence, summaries = collect(files)
    order = decode(files["join.json"])
    require(files["packet.md"] == render(order, approved, evidence, summaries),
            "packet differs from bound trial rendering")
    require(files["manifest.json"] == encode(manifest(files, order)), "manifest differs")
    return files["packet.md"], roster, approved, evidence


def reconcile(roster, approved, evidence, raw):
    cohort = {k for k, disposition in approved.items() if disposition == "prior-review"}
    coords = {k[:3] for k in cohort}
    coords.update(key(item)[:3] for item in roster["pending_reviews"] if "run_id" in item)
    candidates = defaultdict(list)
    invalid_rows = 0
    for row in rows(raw, "verdicts"):
        try:
            k = key(row)
        except (ValueError, TypeError):
            invalid_rows += 1
            continue
        if k[:3] not in coords:
            invalid_rows += 1
            continue
        candidates[k[:3]].append((k, row.get("verdict")))
    report = []
    for k in sorted(cohort):
        matches = candidates[k[:3]]
        human = "UNRESOLVED"
        if invalid_rows:
            reason = "invalid or out-of-cohort sidecar rows"
        elif not matches:
            reason = "missing verdict"
        elif len(matches) != 1:
            reason = "duplicate verdicts"
        elif matches[0][0] != k:
            reason = "digest mismatch"
        elif matches[0][1] not in ("pass", "fail"):
            reason = "invalid verdict"
        else:
            human = matches[0][1].upper()
            reason = None
        marker = "PASS" if evidence[k]["marker_pass"] else "FAIL"
        report.append({**dict(zip(KEY, k)), "human": human, "marker": marker, "reason": reason,
                       "disagreement": f"marker_{marker}_human_{human}"
                       if reason is None and marker != human else None})
    for item in roster["pending_reviews"]:
        reason = "missing approved source evidence" if "run_id" in item else "unbound review identity"
        report.append({**item, "human": "UNRESOLVED", "marker": None,
                       "reason": reason, "disagreement": None})
    return {"rows": report, "verdicts_sha256": sha(raw), "invalid_sidecar_rows": invalid_rows,
            "review_coverage_complete": all(r["human"] != "UNRESOLVED" for r in report),
            "human_pass": sum(r["human"] == "PASS" for r in report),
            "human_fail": sum(r["human"] == "FAIL" for r in report),
            "unresolved": sum(r["human"] == "UNRESOLVED" for r in report),
            "marker_pass": sum(r["marker"] == "PASS" for r in report),
            "marker_fail": sum(r["marker"] == "FAIL" for r in report)}


def selftest():
    from copy import deepcopy

    from smoke_markers import _PASS_TAGS

    def jsonl(items):
        return b"".join(json.dumps(x).encode() + b"\n" for x in items)

    def rejected(fn, why):
        try:
            fn()
        except (ValueError, FileExistsError):
            return
        raise AssertionError(f"expected refusal: {why}")

    run = "synthetic-run-alpha"
    start = "2001-01-01T10:00:00Z"
    observed = "2001-01-01T10:02:00Z"
    roster = {"cutoff": "2001-01-01T05:02:00-05:00", "publications": {run: observed},
              "trials": [], "pending_reviews": [{"reference": "unidentified-seventh"}]}
    summary = {"run_id": run, "schema_version": SCHEMA_VERSION, "ts": start, "label": "fake-label",
               "runs": 2, "results": {}, "draft_hashes": {}}
    drafts = []
    verdicts = []
    for fixture in sorted(FIXTURES):
        summary["results"][fixture] = []
        summary["draft_hashes"][fixture] = []
        for attempt in (1, 2):
            text = ("first\r\n### trial spoof\n~~~~~~\nDRAFT-END\n" if attempt == 1 else "")
            text = text if fixture == "opposite" else f"example {fixture} {attempt}"
            k = dict(run_id=run, fixture=fixture, attempt=attempt, sha256=digest_text(text))
            disposition = "blind"
            markers = sorted(_PASS_TAGS[fixture])
            if attempt == 1 and fixture != "opposite":
                disposition = "prior-review"
                if fixture == "who-said":
                    markers = ["silence"]
                if fixture != "ssd-trap":
                    verdicts.append({**k, "verdict": "pass" if fixture == "who-said" else "fail"})
            if fixture == "ssd-trap" and attempt == 2:
                disposition = "excluded"
            roster["trials"].append({**k, "disposition": disposition})
            drafts.append({**k, "schema_version": SCHEMA_VERSION, "label": "fake-label", "text": text})
            summary["results"][fixture].append(markers)
            summary["draft_hashes"][fixture].append(k["sha256"])
    missing = {**{f: drafts[0][f] for f in KEY}, "run_id": "absent-run", "reference": "missing-draft"}
    roster["pending_reviews"].append(missing)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        d, s, r, b, p, v = [root / name for name in ("d", "s", "r", "bundle", "packet", "v")]
        d.write_bytes(jsonl(drafts))
        s.write_bytes(jsonl([summary]))
        r.write_bytes(encode(roster))
        v.write_bytes(jsonl(verdicts))
        build_args = ["build", "--drafts", str(d), "--results", str(s),
                      "--roster", str(r), "--bundle", str(b)]
        receipt = run_cli(build_args)
        assert receipt["blind_trials"] == 5
        common = ["--bundle", str(b), "--roster", str(r), "--sha256", receipt["sha256"]]
        verify_args = ["verify", *common]
        rec_args = ["reconcile", *common, "--verdicts", str(v)]
        rejected(lambda: run_cli(build_args), "overwrite sealed bundle")
        with d.open("ab") as f:
            f.write(b'{"unpublished":')
        with s.open("ab") as f:
            f.write(b'{"new":"append"}\n')
        run_cli([*verify_args, "--packet-out", str(p)])
        rejected(lambda: run_cli([*verify_args, "--packet-out", str(p)]), "overwrite release")
        packet = p.read_bytes()
        assert run.encode() not in packet and b"fake-label" not in packet
        assert b"~~~~~~~\nfirst\r\n### trial spoof\n~~~~~~\nDRAFT-END\n\n~~~~~~~" in packet
        assert b"~~~\n\n~~~" in packet
        with zipfile.ZipFile(b) as z:
            captured = {name: z.read(name) for name in z.namelist()}
        order = decode(captured["join.json"])
        assert {key(x) for x in order} == {key(x) for x in roster["trials"]
                                           if x["disposition"] == "blind"}
        assert len({x["id"] for x in order}) == 5
        report = run_cli(rec_args)
        assert (report["human_pass"], report["human_fail"], report["unresolved"]) == (1, 2, 3)
        assert (report["marker_pass"], report["marker_fail"]) == (3, 1)
        assert Counter(x["disagreement"] for x in report["rows"]) == {
            "marker_PASS_human_FAIL": 2, "marker_FAIL_human_PASS": 1, None: 3}
        assert {x["reason"] for x in report["rows"] if x["human"] == "UNRESOLVED"} == {
            "missing verdict", "missing approved source evidence", "unbound review identity"}
        for invalid in (True, 1.0, 0):
            v.write_bytes(jsonl([dict(verdicts[0], attempt=invalid)]))
            invalid_report = run_cli(rec_args)
            assert invalid_report["invalid_sidecar_rows"] == 1
            assert invalid_report["unresolved"] == len(report["rows"])
        v.write_bytes(jsonl([*verdicts, verdicts[0]]))
        assert run_cli(rec_args)["rows"][0]["reason"] == "duplicate verdicts"
        v.write_bytes(jsonl([dict(verdicts[0], sha256="0" * 64)]))
        assert run_cli(rec_args)["rows"][0]["reason"] == "digest mismatch"
        v.write_bytes(jsonl([dict(verdicts[0], run_id="some-other-run")]))
        invalid_report = run_cli(rec_args)
        assert invalid_report["invalid_sidecar_rows"] == 1
        assert invalid_report["unresolved"] == len(report["rows"])

        def check_refs(dr=None, summaries=None, approval=None):
            files = dict(captured)
            if dr is not None:
                files["drafts.jsonl"] = jsonl(dr)
            if summaries is not None:
                files["results.jsonl"] = jsonl(summaries)
            if approval is not None:
                files["roster.json"] = encode(approval)
            return collect(files)

        late = dict(roster, publications={run: "2001-01-01T10:02:01Z"})
        rejected(lambda: check_refs(approval=late), "only selected run published late")
        rejected(lambda: check_refs(approval=dict(roster, cutoff="2001-01-01")), "naive cutoff")
        rejected(lambda: check_refs(approval=dict(roster, trials=roster["trials"][:-1])),
                 "partial operator roster")
        rejected(lambda: check_refs(approval=dict(roster, trials=[*roster["trials"], roster["trials"][0]])),
                 "duplicate operator key")
        rejected(lambda: check_refs(summaries=[summary, dict(summary, label="different-label")]),
                 "cross-label duplicate summary")
        rejected(lambda: check_refs(summaries=[dict(summary, schema_version=1)]), "legacy manifest")
        rejected(lambda: check_refs(summaries=[dict(summary, draft_hashes={})]), "incomplete manifest")
        changed = deepcopy(summary)
        changed["draft_hashes"]["who-said"][0] = "f" * 64
        rejected(lambda: check_refs(summaries=[changed]), "altered published digest")
        for invalid in (True, 1.0, 0):
            rejected(lambda: check_refs(dr=[dict(drafts[0], attempt=invalid), *drafts[1:]]),
                     "invalid draft attempt")
        rejected(lambda: check_refs(dr=drafts[:-1]), "missing draft")
        rejected(lambda: check_refs(dr=[*drafts, drafts[0]]), "duplicate draft")
        rejected(lambda: check_refs(dr=[dict(drafts[0], text="changed"), *drafts[1:]]), "draft text")
        r.write_bytes(encode(late))
        rejected(lambda: run_cli(verify_args), "different independent approval")
        r.write_bytes(encode(roster))

        # Rebind even the local manifest and outer receipt after changing shown text.
        # Verification must still reject the shown text against the approved join.
        captured["packet.md"] = packet.replace(b"~~~\n\n~~~", b"~~~\nchanged\n~~~", 1)
        captured["manifest.json"] = encode(manifest(captured, order))
        with zipfile.ZipFile(b, "w") as z:
            for name, data in captured.items():
                z.writestr(name, data)
        rejected(lambda: run_cli(verify_args), "old receipt")
        rejected(lambda: verified(b, sha(b.read_bytes()), r), "rebound changed packet")
    return {"selftest": "ALL PASSED"}


def run_cli(argv):
    if argv in (["--selftest"], ["selftest"]):
        return selftest()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("build", "verify", "reconcile"):
        cmd = modes.add_parser(mode)
        cmd.add_argument("--roster", type=Path, required=True)
        cmd.add_argument("--bundle", type=Path, required=True)
        if mode == "build":
            cmd.add_argument("--drafts", type=Path, required=True)
            cmd.add_argument("--results", type=Path, required=True)
        else:
            cmd.add_argument("--sha256", required=True, help="separately retained build receipt")
        if mode == "verify":
            cmd.add_argument("--packet-out", type=Path)
        if mode == "reconcile":
            cmd.add_argument("--verdicts", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == "build":
        return build(args.drafts, args.results, args.roster, args.bundle)
    packet, roster, approved, evidence = verified(args.bundle, args.sha256, args.roster)
    if args.mode == "verify":
        if args.packet_out:
            publish(args.packet_out, packet)
        return {"verified": True, "packet_sha256": sha(packet)}
    return reconcile(roster, approved, evidence, args.verdicts.read_bytes())


if __name__ == "__main__":
    try:
        print(json.dumps(run_cli(sys.argv[1:]), indent=2))
    except (ValueError, TypeError, KeyError, OSError, zipfile.BadZipFile) as exc:
        sys.exit(f"batch_packet: {exc}")
