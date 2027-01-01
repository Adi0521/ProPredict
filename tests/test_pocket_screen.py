import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("scipy")
pytest.importorskip("rdkit")

from benchmarks.pocket_screen import summarize  # noqa: E402


def test_summary_accounts_for_direct_and_non_direct_rows_once():
    ledger = pd.DataFrame(
        [["a", "1", "s1", "direct", ""], ["b", "2", "s1", "duplicate", "a:1"], ["b", "3", "", "manual", "missing"]],
        columns=["source", "source_id", "system_id", "route", "reason"],
    )
    evidence = ledger.iloc[:1].assign(source_tier="primary_review").drop(columns=["route", "reason"])
    assert summarize(ledger, evidence).groupby("stage").records.sum().to_dict() == {"metadata": 3, "evidence": 1}
    for invalid in (evidence.iloc[:0], pd.concat([evidence, evidence]), evidence.assign(source_id="4")):
        with pytest.raises(ValueError, match="does not match"):
            summarize(ledger, invalid)


def test_history_joins_only_an_unambiguous_verified_alias():
    from benchmarks.screen_queue import merge_history

    row = dict(
        entry="1abc",
        chain="A",
        ccd="LIG",
        sequence="P",
        structure="S",
        pocket_50="p",
        ligand_id="1abc__1__1.B",
        ligand_50="x",
        ligand_70="y",
    )
    current = {"direct": row, "extra": dict(row, ligand_id="new")}
    aliases, added = merge_history(current, {"archive": row})
    assert aliases == {"direct": "archive", "extra": "extra"}
    assert set(added) == {"extra"}
    with pytest.raises(ValueError, match="mismatch"):
        merge_history(current, {"archive": dict(row, chain="B")})
    with pytest.raises(ValueError, match="ambiguous"):
        merge_history(current, {"archive": row, "another": row})


def test_review_order_is_balanced_and_independent_of_input_order():
    from benchmarks.screen_policy import load_policy
    from benchmarks.screen_queue import prioritize

    standard = dict(
        source="astex",
        source_id="a",
        taxonomy="human",
        source_tier="primary_review",
        component_route="standard_review",
        terminal_route="complete",
        review_notes="",
        companions="",
        holds="",
    )
    evidence = pd.DataFrame(
        [
            dict(standard, system_id="c"),
            dict(standard, system_id="b"),
            dict(standard, system_id="a", terminal_route="tag_only_review", review_notes="terminal_missing"),
            dict(standard, system_id="d", source_tier="unresolved"),
            dict(standard, system_id="e", terminal_route="mapping_hold", component_route="component_hold"),
            dict(standard, system_id="f", component_route="unknown_role"),
            dict(standard, system_id="g", review_notes="insertion_code"),
        ]
    )
    labels = {"b": "1", "c": "1", "a": "2", "e": "3", "f": "4", "g": "5"}
    policy = load_policy()
    result = prioritize(evidence, labels, policy)
    assert result.system_id.tolist() == ["b", "a", "f", "e", "g", "c"]
    assert result.group_size.tolist() == [2, 1, 1, 1, 1, 2]
    assert result.priority.tolist() == ["standard", "tag_only", "component", "construct", "other", "standard"]
    pd.testing.assert_frame_equal(result, prioritize(evidence.iloc[::-1], labels, policy))
    assert prioritize(evidence.iloc[:0], {}, policy).empty
    with pytest.raises(ValueError, match="ungrouped"):
        prioritize(evidence, {}, policy)


def test_backlog_separates_missing_evidence_and_unresolved_identities():
    from benchmarks.screen_policy import load_policy
    from benchmarks.screen_queue import backlog

    ledger = pd.DataFrame([dict(source="a", source_id="1", system_id="", route="manual", reason="ambiguous_identity")])
    evidence = pd.concat(
        [
            ledger.assign(source_id="2", blocking_reasons="missing_revision"),
            ledger.assign(source_id="3", blocking_reasons="incomplete_backbone"),
        ]
    )
    assert backlog(ledger, evidence, load_policy()).priority.tolist() == ["manual", "missing_evidence"]
