import pytest

pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("scipy")

from benchmarks.foldbench_overlap import BASELINE, compare  # noqa: E402
from benchmarks.ligand_series import ROOT, _read  # noqa: E402
from benchmarks.review_bridges import read_rows  # noqa: E402


def test_primary_records_share_all_three_labels_with_prior_primary_reviews():
    old = read_rows()
    astex = read_rows(ROOT / "astex-labels.csv")
    assert len(astex) == 19
    assert len([r for r in astex.values() if r["tier"] != "screened_out"]) == 9
    matches = {}
    for key, r in astex.items():
        if r["tier"] == "primary_review":
            matches[key] = sum(
                x["tier"] == "primary_review" and all(r[k] == x[k] for k in ("sequence", "structure", "pocket_50"))
                for x in old.values()
            )
    assert matches == {"astex:1S3V_TQD": 4, "astex:1V4S_MRK": 2, "astex:1XOZ_CIA": 1}


def test_compare_scopes_retains_prior_screened_out_connection():
    old = read_rows()
    fold = read_rows(ROOT / "foldbench-labels.csv")
    astex = read_rows(ROOT / "astex-labels.csv")
    accepted = {d["pair_id"] for d in _read(ROOT / "pocket-ligand-evidence.csv") if d["evidence"] != "shared_feature"}
    links = [(r["row_a"], r["row_b"]) for r in _read(ROOT / "pocket-ligand-pairs.csv") if r["pair_id"] in accepted]
    matched = {k: v for k, v in fold.items() if v["tier"] != "screened_out"}
    selected = {k: v for k, v in astex.items() if v["tier"] != "screened_out"}
    assert compare(old | matched, selected, BASELINE, links) == (17, 0, 17)
    broad_links = links + [("1s0x__1__1.A__1.B", "fold:8okg-assembly1:A:C")]
    assert compare(old | fold, astex, BASELINE, broad_links) == (16, 0, 16)
    previous = {(r["scope"], r["policy"]): r["total_primary_groups"] for r in _read(ROOT / "foldbench-overlap.csv")}
    for row in _read(ROOT / "astex-overlap.csv"):
        assert row["total_primary_groups"] == previous[row["scope"].removeprefix("before_"), row["policy"]]
        assert row["new_primary_groups"] == "0"
