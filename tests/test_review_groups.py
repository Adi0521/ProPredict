from benchmarks.review_groups import connected_groups


def test_connected_groups_finds_transitive_links_and_canonical_ids():
    rows = {
        "z": {"family": "shared", "source": ""},
        "m": {"family": "middle", "source": "feed"},
        "a": {"family": "", "source": "feed"},
        "q": {"family": "middle", "source": "other"},
        "solo": {},
    }

    assert connected_groups(rows, ("family", "source")) == {
        "z": "z",
        "m": "a",
        "a": "a",
        "q": "a",
        "solo": "solo",
    }


def test_connected_groups_keeps_fields_in_separate_namespaces():
    rows = {
        "one": {"left": "same"},
        "two": {"right": "same"},
        "three": {},
    }

    assert connected_groups(rows, ("left", "right")) == {
        "one": "one",
        "two": "two",
        "three": "three",
    }


def test_connected_groups_ignores_missing_and_whitespace_labels():
    rows = {
        "b": {"group": "  "},
        "a": {},
        "c": {"group": "x"},
        "d": {"group": "x"},
    }

    assert connected_groups(rows, ("group",)) == {
        "b": "b",
        "a": "a",
        "c": "c",
        "d": "c",
    }
