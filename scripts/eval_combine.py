"""Offline smoke review. Usage: eval_combine.py RESULTS DRAFTS VERDICTS

Active verdict rows: {run_id (or legacy ts), fixture, attempt (1-based),
sha256 (64 lowercase hex characters), verdict ("pass" or "fail")}.
A run_id never falls back to ts. Historical short checksums are compared only
as producer consistency checks; review identity always requires a full digest.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from smoke_markers import FIXTURES, SCHEMA_VERSION, digest_text, fixture_passed, journal


def rows(path, label, diagnostics):
    with path.open("rb") as stream:
        for _, row in journal(stream, label, recoverable=label != "verdicts"):
            if row is None:
                diagnostics.append({"error": f"interrupted {label} tail excluded"})
            else:
                yield row


def run_key(row):
    if "schema_version" in row:
        if type(row["schema_version"]) is not int or row["schema_version"] != SCHEMA_VERSION:
            raise ValueError("unsupported smoke schema version")
        field = "run_id"
    else:
        field = "run_id" if "run_id" in row else "ts"
    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError("missing run identifier")
    return field, value


def index(rows):
    groups = defaultdict(list)
    for row in rows:
        fixture, attempt = row.get("fixture"), row.get("attempt")
        if not isinstance(fixture, str) or not fixture or type(attempt) is not int or attempt < 1:
            raise ValueError("invalid fixture or attempt")
        groups[(*run_key(row), fixture, attempt)].append(row)
    return groups


def review(drafts, reviews, recorded, hardened):
    if len(drafts) != 1 or len(reviews) > 1:
        return "UNREVIEWABLE", "missing or ambiguous evidence"
    draft = drafts[0]
    if hardened and draft.get("schema_version") != SCHEMA_VERSION:
        return "UNREVIEWABLE", "draft schema mismatch"
    if not isinstance(draft.get("text"), str):
        return "UNREVIEWABLE", "missing draft text"
    digest = digest_text(draft["text"])
    for check in (recorded, draft.get("sha256")):
        if check != digest and (hardened or check != digest[:16]):
            return "UNREVIEWABLE", "draft checksum missing or changed"
    if not reviews:
        return "UNREVIEWED", "missing human verdict"
    verdict = reviews[0]
    if verdict.get("sha256") != digest:
        return "UNREVIEWABLE", "human digest mismatch"
    if verdict.get("verdict") not in ("pass", "fail"):
        raise ValueError("invalid human verdict")
    return verdict["verdict"].upper(), None


def complete_manifest(row):
    count = row.get("runs")
    if type(count) is not int or count < 1:
        return False
    for field in ("results", "draft_hashes"):
        groups = row.get(field)
        if not isinstance(groups, dict) or groups.keys() != FIXTURES:
            return False
        if any(not isinstance(group, list) or len(group) != count for group in groups.values()):
            return False
    return True


def unresolved_provenance(row):
    data = row.get("provenance")
    data = data if isinstance(data, dict) else {}
    missing = []
    for key, size in (("build_sha", 40), ("model_digest", 64)):
        value = data.get(key)
        if not isinstance(value, str) or not re.fullmatch(f"[0-9a-f]{{{size}}}", value):
            missing.append(key)
    configs = data.get("tool_configs")
    if not isinstance(configs, list) or not configs or not all(
        isinstance(c, dict) and isinstance(c.get("tools"), list)
        and all(isinstance(name, str) and name for name in c["tools"])
        and "tool_choice" in c for c in configs
    ):
        missing.append("tool_configs")
    return missing


def combine(results, drafts, verdicts):
    runs = defaultdict(list)
    annotations = 0
    for row in results:
        if "results" not in row and "schema_version" not in row:
            if (row.get("type") == "annotation" or isinstance(row.get("note"), str)
                    or isinstance(row.get("annotation"), str)) and not {"verdict", "draft_hashes", "runs"} & row.keys():
                annotations += 1
                continue
            raise ValueError("invalid result record")
        runs[run_key(row)].append(row)

    drafts, verdicts = index(drafts), index(verdicts)
    attempts = []
    disagreements = {"marker_pass_human_fail": 0, "marker_fail_human_pass": 0}
    reviewed, markers = Counter(), Counter()
    diagnostics = []
    for identity, group in runs.items():
        if len(group) != 1:
            diagnostics.append({"run": identity, "error": "duplicate run excluded; quality unknown"})
            continue
        row = group[0]
        hardened = "schema_version" in row
        if hardened:
            if not complete_manifest(row):
                diagnostics.append({"run": identity, "error": "incomplete fixture or attempt manifest; excluded"})
                continue
            missing = unresolved_provenance(row)
            if missing:
                diagnostics.append({"run": identity, "error": "unresolved provenance", "fields": missing})
        if not isinstance(row["results"], dict) or not row["results"]:
            raise ValueError("invalid results mapping")
        for fixture, samples in row["results"].items():
            if not isinstance(samples, list) or not samples or len(samples) != row.get("runs", len(samples)):
                raise ValueError("invalid attempt count")
            hashes = row.get("draft_hashes", {}).get(fixture, [])
            for attempt, tags in enumerate(samples, 1):
                if not isinstance(tags, list) or not tags or not all(isinstance(tag, str) for tag in tags):
                    raise ValueError("invalid marker tags")
                key = (*identity, fixture, attempt)
                expected = hashes[attempt-1] if isinstance(hashes, list) and len(hashes) == len(samples) else None
                evidence = drafts.pop(key, [])
                state, reason = review(evidence, verdicts.pop(key, []), expected, hardened)
                marker = "PASS" if fixture_passed(fixture, tags) else "FAIL"
                if marker == "PASS" and state == "FAIL":
                    disagreements["marker_pass_human_fail"] += 1
                if marker == "FAIL" and state == "PASS":
                    disagreements["marker_fail_human_pass"] += 1
                markers[marker] += 1
                reviewed[state] += 1
                attempts.append({identity[0]: identity[1], "fixture": fixture, "attempt": attempt,
                                 "sha256": digest_text(evidence[0]["text"]) if state != "UNREVIEWABLE" else None,
                                 "script_only_marker": marker, "human": state, "diagnostic": reason})
    for label, unmatched in (("draft", drafts), ("verdict", verdicts)):
        if unmatched:
            diagnostics.append({"error": f"unmatched {label} rows excluded", "count": sum(map(len, unmatched.values()))})
    return {"attempts": attempts, "script_only_counts": dict(markers), "human_counts": dict(reviewed),
            "reviewed_total": reviewed["PASS"] + reviewed["FAIL"], "annotations": annotations,
            "disagreements": disagreements, "diagnostics": diagnostics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "drafts", "verdicts"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        diagnostics = []
        report = combine(*(rows(getattr(args, label), label, diagnostics)
                           for label in ("results", "drafts", "verdicts")))
        report["diagnostics"].extend(diagnostics)
    except (OSError, ValueError, AttributeError) as exc:
        parser.exit(2, f"Cannot combine evidence: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
