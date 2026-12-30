import pytest

from benchmarks.ligand_reconciliation import review_sets, summary
from benchmarks.ligand_series import ROOT, _read
from benchmarks.review_bridges import BASELINE, read_rows
from benchmarks.review_groups import connected_groups


def _inputs():
    return [
        _read(ROOT / f"pocket-ligand-{name}.csv")
        for name in ("evidence", "blind-cases", "second-calls", "reconciliation")
    ]


def test_reject_misassigned_endpoints_and_incomplete_reviews():
    first, packet, second, key = _inputs()
    with pytest.raises(ValueError, match="coverage"):
        review_sets(first, packet, second[:-1], key)
    with pytest.raises(ValueError, match="unique"):
        review_sets(first, packet, second + [second[0]], key)
    key[0]["pair_id"], key[1]["pair_id"] = key[1]["pair_id"], key[0]["pair_id"]
    with pytest.raises(ValueError, match="endpoint"):
        review_sets(first, packet, second, key)


def test_replay_all_scenarios_against_row_graph():
    scenarios = review_sets(*_inputs())
    assert scenarios["first"] - scenarios["second"] == {"P12", "P21", "P22"}
    assert scenarios["first"] - scenarios["reconciled"] == {"P21", "P22"}
    assert scenarios["retain_if_either_review_flags"] == scenarios["first"]
    output = list(summary())
    assert [{k: str(v) for k, v in row.items()} for row in output] == _read(
        ROOT / "pocket-ligand-reconciled-counts.csv"
    )
    links = _read(ROOT / "pocket-ligand-pairs.csv")
    for result in output:
        rows = read_rows(ROOT / "pocket-overlap-labels.csv")
        accepted = scenarios[result["scenario"]]
        fields = list(BASELINE)
        for idx, link in enumerate(links):
            if link["pair_id"] in accepted:
                field = f"edge_{idx}"
                rows[link["row_a"]][field] = rows[link["row_b"]][field] = "linked"
                fields.append(field)
        components = connected_groups(rows, tuple(fields))
        primary = {components[k] for k, row in rows.items() if row["tier"] == "primary_review"}
        assert result["primary_groups"] == len(primary)
