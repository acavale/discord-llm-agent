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
