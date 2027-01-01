import pytest

from benchmarks.reference_mix import summarize_mix


def _row(
    source_id, tier, reader_pass, positions, ligand_atoms, internal="0", terminal="0", hetero="False", partial="False"
):
    return {
        "source_id": source_id,
        "tier": tier,
        "reader_pass": reader_pass,
        "declared_positions": str(positions),
        "ligand_atoms": str(ligand_atoms),
        "internal_missing": internal,
        "terminal_missing": terminal,
        "extra_hetero": hetero,
        "pocket_partial": partial,
    }


def test_summarizes_all_groups_and_strictly_above_queue_medians():
    rows = [
        _row("a", "primary_review", "True", 10, 2, internal="1", hetero="True"),
        _row("b", "sensitivity_review", "False", 20, 4, terminal="2", partial="True"),
        _row("c", "unresolved", "True", 30, 6),
    ]

    result = summarize_mix(rows)
    assert [row["group"] for row in result] == [
        "queue",
        "reader_pass",
        "primary_review",
        "sensitivity_review",
        "unresolved",
        "both_review",
    ]
    queue, reader, primary, sensitivity, unresolved, both = result
    assert queue["n"] == 3
    assert queue["median_declared_positions"] == 20
    assert queue["median_ligand_atoms"] == 4
    assert queue["internal_gap_n"] == queue["terminal_gap_n"] == 1
    assert queue["extra_hetero_n"] == queue["pocket_partial_n"] == 1
    assert queue["declared_above_queue_median_n"] == 1
    assert queue["ligand_above_queue_median_n"] == 1
    assert reader["n"] == 2
    assert primary["n"] == sensitivity["n"] == unresolved["n"] == 1
    assert both["n"] == 2


def test_preserves_empty_groups_with_undefined_medians():
    result = summarize_mix([])
    assert len(result) == 6
    assert all(row["n"] == 0 for row in result)
    assert all(row["median_declared_positions"] is None for row in result)
    assert all(row["median_ligand_atoms"] is None for row in result)
    assert all(row["declared_above_queue_median_n"] == 0 for row in result)


@pytest.mark.parametrize(
    "rows",
    [
        [_row("same", "primary_review", "True", 1, 1), _row("same", "unresolved", "False", 2, 2)],
        [_row("a", "other", "True", 1, 1)],
        [_row("a", "primary_review", "true", 1, 1)],
        [_row("a", "primary_review", "True", 0, 1)],
        [_row("a", "primary_review", "True", 1, -1)],
        [_row("a", "primary_review", "True", 1, 1, internal="-1")],
        [_row("a", "primary_review", "True", 1, 1, terminal="0.5")],
    ],
)
def test_rejects_duplicate_ids_or_invalid_values(rows):
    with pytest.raises(ValueError):
        summarize_mix(rows)


def test_inconsistent_missing_counts_are_rejected():
    with pytest.raises(ValueError, match="exceed"):
        summarize_mix([_row("a", "unresolved", "False", 5, 2, internal="4", terminal="2")])


def test_committed_mix_reproduces_from_the_review_table(capsys):
    from benchmarks.reference_mix import main
    from benchmarks.reference_tiers import AUDIT_DIR

    main()
    assert capsys.readouterr().out == (AUDIT_DIR / "pocket-review-mix.csv").read_text()
