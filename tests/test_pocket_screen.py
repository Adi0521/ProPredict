import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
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
