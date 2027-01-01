import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("scipy")
pytest.importorskip("rdkit")

from benchmarks.plinder_expansion_overlap import ROOT, review_sets  # noqa: E402


def test_focus_keeps_tag_reviews_separate_and_excludes_other_notes_and_component_holds():
    rows = pd.DataFrame(
        [
            ("a", "standard_review", "", "complete"),
            ("b", "standard_review", "terminal_missing", "tag_only_review"),
            ("c", "standard_review", "terminal_missing|extra_hetero", "tag_only_review"),
            ("d", "component_scope_review", "", "complete"),
            ("e", "standard_review", "terminal_missing", "aligned_terminus_hold"),
            ("f", "standard_review", "", "mapping_hold"),
        ],
        columns=["system_id", "component_route", "review_notes", "terminal_route"],
    )
    assert review_sets(rows) == ({"a"}, {"b"})


def test_grouping_preserves_all_tiers_and_projects_onto_the_review_subset():
    def read(table):
        return pd.read_csv(ROOT / f"plinder-expansion-{table}.csv", keep_default_na=False)

    source = read("review").set_index("system_id", verify_integrity=True)
    labels = read("labels").set_index("row_id", verify_integrity=True)
    assert set(labels.index) == set(source.index)
    assert labels.tier.eq(source.source_tier).all()
    assert labels.entry.eq(source.entry_pdb_id).all()
    assert labels[["sequence", "structure", "ligand_50", "ligand_70", "pocket_50"]].ne("").all().all()

    groups = read("groups").set_index("system_id", verify_integrity=True)
    complete, tags = review_sets(read("checks"))
    assert set(groups.index[groups.route.eq("complete")]) == complete
    assert set(groups.index[groups.route.eq("tag_only_review")]) == tags
    assert groups.groupby("provisional_group").touches_prior_records.nunique().eq(1).all()
    counts = read("overlap").set_index(["scope", "policy"], verify_integrity=True)
    assert len(counts) == 20
    assert (counts.prior_primary_groups_after_links + counts.new_primary_groups).eq(counts.total_primary_groups).all()
    policy = "retain_if_either_review_flags"
    broad = counts.loc[("broad", policy)]
    assert counts.loc[("before_broad", policy), "total_primary_groups"] == 16
    assert broad.total_primary_groups == 26
    assert broad.complete_groups == groups.loc[sorted(complete)].provisional_group.nunique()
    assert broad.complete_and_tag_groups == groups.provisional_group.nunique()
    outside = groups[~groups.touches_prior_records]
    assert broad.complete_and_tag_groups_outside_prior_rows == outside.provisional_group.nunique()
