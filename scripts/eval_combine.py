"""Offline smoke review. Usage: eval_combine.py RESULTS DRAFTS VERDICTS

Active verdict rows: {run_id (or legacy ts), fixture, attempt (1-based),
sha256 (64 lowercase hex characters), verdict ("pass" or "fail")}.
A run_id never falls back to ts. Historical short checksums are compared only
as producer consistency checks; review identity always requires a full digest.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from smoke_markers import fixture_passed


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for n, line in enumerate(stream, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except ValueError:
                    raise ValueError(f"invalid JSON on line {n}") from None
                if not isinstance(row, dict):
                    raise ValueError(f"expected object on line {n}")
                yield row


def run_key(row):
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


def review(drafts, reviews, recorded):
    if len(drafts) != 1 or len(reviews) > 1:
        return "UNREVIEWABLE", "missing or ambiguous evidence"
    draft = drafts[0]
    if not isinstance(draft.get("text"), str):
        return "UNREVIEWABLE", "missing draft text"
    digest = hashlib.sha256(draft["text"].encode("utf-8")).hexdigest()
    for check in (recorded, draft.get("sha256")):
        if check not in (digest, digest[:16]):
            return "UNREVIEWABLE", "draft checksum missing or changed"
    if not reviews:
        return "UNREVIEWED", "missing human verdict"
    verdict = reviews[0]
    if verdict.get("sha256") != digest:
        return "UNREVIEWABLE", "human digest mismatch"
    if verdict.get("verdict") not in ("pass", "fail"):
        raise ValueError("invalid human verdict")
    return verdict["verdict"].upper(), None


def combine(results, drafts, verdicts):
    drafts, verdicts = index(drafts), index(verdicts)
    runs = defaultdict(list)
    annotations = 0
    for row in results:
        if "results" not in row:
            if (row.get("type") == "annotation" or isinstance(row.get("note"), str)
                    or isinstance(row.get("annotation"), str)) and not {"verdict", "draft_hashes", "runs"} & row.keys():
                annotations += 1
                continue
            raise ValueError("invalid result record")
        runs[run_key(row)].append(row)

    attempts = []
    reviewed, markers = Counter(), Counter()
    diagnostics = []
    for identity, group in runs.items():
        if len(group) != 1:
            diagnostics.append({"run": identity, "error": "duplicate run excluded; quality unknown"})
            continue
        row = group[0]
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
                state, reason = review(drafts.pop(key, []), verdicts.pop(key, []), expected)
                marker = "PASS" if fixture_passed(fixture, tags) else "FAIL"
                markers[marker] += 1
                reviewed[state] += 1
                attempts.append({identity[0]: identity[1], "fixture": fixture, "attempt": attempt,
                                 "script_only_marker": marker, "human": state, "diagnostic": reason})
    for label, unmatched in (("draft", drafts), ("verdict", verdicts)):
        if unmatched:
            diagnostics.append({"error": f"unmatched {label} rows excluded", "count": sum(map(len, unmatched.values()))})
    return {"attempts": attempts, "script_only_counts": dict(markers), "human_counts": dict(reviewed),
            "reviewed_total": reviewed["PASS"] + reviewed["FAIL"], "annotations": annotations,
            "diagnostics": diagnostics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "drafts", "verdicts"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        report = combine(rows(args.results), rows(args.drafts), rows(args.verdicts))
    except (OSError, ValueError, AttributeError) as exc:
        parser.exit(2, f"Cannot combine evidence: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
