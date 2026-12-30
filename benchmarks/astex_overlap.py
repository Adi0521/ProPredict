"""Measure incremental Astex group coverage after FoldBench, retaining prior links."""

import pandas as pd

from benchmarks.foldbench_overlap import compare_scopes, grouping_labels, main
from benchmarks.ligand_series import ROOT
from benchmarks.review_bridges import read_rows


def labels(sources, root=ROOT):
    roster = pd.read_csv(root / "astex-screen.csv", dtype=str, keep_default_na=False)
    rows = roster[roster.reason_code.isin(["matched", "not_qualifying"])].copy()
    if len(rows) != roster.chain_length.ne("").sum():
        raise ValueError("unresolved Astex identity in broad grouping roster")
    rows = rows.rename(columns={"entry_pdb_id": "entry", "system_id": "requested_system"})
    rows["row_id"] = "astex:" + rows.source_id
    reviewed = pd.read_csv(root / "astex-review.csv", dtype=str, keep_default_na=False)
    matched = rows.reason_code.eq("matched")
    if set(rows.loc[matched, "source_id"]) != set(reviewed.source_id):
        raise ValueError("reviewed Astex IDs differ from the matched roster")
    rows = rows.merge(
        reviewed[["source_id", "system_id", "tier"]],
        left_on=["source_id", "requested_system"],
        right_on=["source_id", "system_id"],
        how="left",
        validate="1:1",
    )
    if not rows.tier.notna().eq(rows.reason_code.eq("matched")).all():
        raise ValueError("reviewed Astex systems differ from the matched roster")
    rows["tier"] = rows.tier.fillna("screened_out")
    return grouping_labels(rows, sources)


def report(sources, root=ROOT):
    old = read_rows(root / "pocket-overlap-labels.csv")
    fold = read_rows(root / "foldbench-labels.csv")
    added = labels(sources, root).set_index("row_id", verify_integrity=True).to_dict("index")
    if {r["entry"] for r in (old | fold).values()} & {r["entry"] for r in added.values()}:
        raise ValueError("Astex accession already reviewed")
    yield from compare_scopes(sources, root, old, fold, added)


if __name__ == "__main__":
    main(labels, report, __doc__)
