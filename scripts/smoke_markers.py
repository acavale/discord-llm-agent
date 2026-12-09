"""Shared smoke marker rules and versioned JSONL artifact format."""
import hashlib
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

SCHEMA_VERSION = 2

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


FIXTURES = frozenset(_PASS_TAGS)


def digest_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _unique_fields(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON field")
        obj[key] = value
    return obj


def journal(stream, label, *, recoverable):
    """Yield (offset, row). None identifies an unpublished final fragment.

    Historical complete JSON objects could lack a final newline. Version 2
    publishers always write one: it is the final byte of a published record.
    """
    line = 0
    while True:
        offset = stream.tell()
        raw = stream.readline()
        if not raw:
            return
        line += 1
        if not raw.strip():
            continue
        terminated = raw.endswith(b"\n")
        try:
            row = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
        except (UnicodeDecodeError, json.JSONDecodeError):
            if not terminated and recoverable:
                yield offset, None
                return
            raise ValueError(f"{label}: invalid JSON on line {line}") from None
        if not isinstance(row, dict):
            raise ValueError(f"{label}: expected object on line {line}")
        if not terminated and recoverable and "schema_version" in row:
            yield offset, None
            return
        yield offset, row


@contextmanager
def publisher_lock(path):
    # A persistent sidecar keeps the lock inode stable. The OS releases the
    # lock on process exit, including after a crash.
    with open(str(path) + ".lock", "a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _tail(stream, label):
    stream.seek(0)
    for offset, row in journal(stream, label, recoverable=True):
        if row is None:
            return offset
    return None


def _append(stream, records, tail):
    if tail is not None:
        stream.truncate(tail)
    end = stream.seek(0, os.SEEK_END)
    if end:
        stream.seek(-1, os.SEEK_END)
        if stream.read(1) != b"\n":
            stream.write(b"\n")
    for row in records:
        stream.write((json.dumps(row) + "\n").encode("utf-8"))
    stream.flush()
    os.fsync(stream.fileno())


def publish(path, summary, drafts):
    """Serialize cooperating writers. No summary until the drafts are durable."""
    path = Path(path)
    with publisher_lock(path), path.open("a+b") as results, open(str(path) + ".drafts.jsonl", "a+b") as evidence:
        result_tail = _tail(results, "results")
        draft_tail = _tail(evidence, "drafts")
        # Both scans finish before either journal is modified.
        _append(evidence, drafts, draft_tail)
        if os.name == "posix":
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        if result_tail is not None or draft_tail is not None:
            print("Recovering interrupted smoke journal tail before publication", file=sys.stderr)
        _append(results, [summary], result_tail)
