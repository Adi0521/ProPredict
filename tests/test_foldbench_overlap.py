import pytest

pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("scipy")

from benchmarks.foldbench_overlap import BASELINE, ROOT, compare, read_rows  # noqa: E402
from benchmarks.ligand_series import _read  # noqa: E402


def test_link_through_excluded_row_and_new_primary():
    old = {"a": dict(sequence="one", tier="primary_review"), "b": dict(sequence="two", tier="primary_review")}
    more = {"new": dict(sequence="three", tier="primary_review"), "out": dict(sequence="two", tier="screened_out")}
    assert compare(old, more, BASELINE, []) == (2, 1, 3)
    assert compare(old, more, BASELINE, [("a", "out")]) == (1, 1, 2)
    with pytest.raises(ValueError, match="duplicate"):
        compare(old, old, BASELINE, [])


def test_committed_foldbench_scope_and_nonmatching_instances():
    rows = read_rows(ROOT / "foldbench-labels.csv")
    reviewed = {k: r for k, r in rows.items() if r["tier"] != "screened_out"}
    assert len(rows) == 140 and len(reviewed) == 27
    assert rows["fold:8qqa-assembly1:A:E"]["requested_system"] == "8qqa__1__1.A__1.E"
    assert rows["fold:7oyp-assembly1:A:C"]["ccd"] == "3I4"
    assert rows["fold:8gsj-assembly1:A:F"]["ligand_id"] == ""
    old = read_rows()
    primary = [r for r in reviewed.values() if r["tier"] == "primary_review"]
    assert len(primary) == 1
    match = next(r for r in old.values() if r["entry"] == "5kab")
    assert match["tier"] == "primary_review"
    assert all(match[field] == primary[0][field] for field in ("sequence", "pocket_50"))
    assert compare(old, reviewed, BASELINE, []) == (22, 0, 22)


def test_reproduce_conservative_effect_with_and_without_screened_out_pair():
    old = read_rows()
    broad = read_rows(ROOT / "foldbench-labels.csv")
    decisions = _read(ROOT / "pocket-ligand-evidence.csv")
    accepted = {d["pair_id"] for d in decisions if d["evidence"] != "shared_feature"}
    edges = [(p["row_a"], p["row_b"]) for p in _read(ROOT / "pocket-ligand-pairs.csv") if p["pair_id"] in accepted]
    assert compare(old, broad, BASELINE, edges) == (17, 0, 17)
    assert compare(old, broad, BASELINE, edges + [("1s0x__1__1.A__1.B", "fold:8okg-assembly1:A:C")]) == (16, 0, 16)
