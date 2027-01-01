import pytest

from benchmarks.deposit_coverage import coverage


def _cif(declared=(1, 2, 3, 4, 5), rows=(), chains=None):
    if chains is None:
        chains = ["A"] * len(declared)
    atom_chains, atom_indices, elements, occupancies = [], [], [], []
    for position, occupancy, element, chain in rows:
        atom_chains.append(chain)
        atom_indices.append(str(position))
        elements.append(element)
        occupancies.append(str(occupancy))
    return {
        "_pdbx_poly_seq_scheme.asym_id": chains,
        "_pdbx_poly_seq_scheme.seq_id": [str(position) for position in declared],
        "_atom_site.label_asym_id": atom_chains,
        "_atom_site.label_seq_id": atom_indices,
        "_atom_site.type_symbol": elements,
        "_atom_site.occupancy": occupancies,
    }


def test_counts_internal_terminal_and_zero_only_separately():
    cif = _cif(rows=[(2, 1.0, "C", "A"), (3, 0.0, "N", "A"), (3, 0.0, "C", "A")])

    assert coverage(cif) == {
        "declared_positions": 5,
        "internal_missing": 0,
        "terminal_missing": 3,
        "zero_only": 1,
    }


def test_absent_middle_position_is_internal_and_mixed_occupancy_is_not_zero_only():
    cif = _cif(
        rows=[(1, 1.0, "C", "A"), (2, 0.0, "C", "A"), (2, 1.0, "N", "A"), (4, 1.0, "C", "A"), (5, 1.0, "C", "A")]
    )

    assert coverage(cif) == {
        "declared_positions": 5,
        "internal_missing": 1,
        "terminal_missing": 0,
        "zero_only": 0,
    }


def test_ignores_nonpolymer_and_hydrogen_atom_rows():
    cif = _cif(rows=[(1, 1.0, "C", "A"), (".", 1.0, "C", "B"), (2, 0.0, "H", "A"), (5, 1.0, "O", "A")])

    assert coverage(cif) == {
        "declared_positions": 5,
        "internal_missing": 3,
        "terminal_missing": 0,
        "zero_only": 0,
    }


@pytest.mark.parametrize(
    "cif",
    [
        _cif(chains=["A", "B", "A", "A", "A"]),
        _cif(declared=(1, 1), rows=[(1, 1.0, "C", "A")]),
        _cif(rows=[(1, 1.0, "C", "A"), (2, "nan", "C", "A")]),
        _cif(rows=[(1, 1.0, "C", "A"), (2, 1.2, "C", "A")]),
        _cif(rows=[(0, 1.0, "C", "A")]),
        _cif(rows=[(1, 1.0, "C", "B")]),
    ],
)
def test_rejects_ambiguous_indices_chains_or_occupancy(cif):
    with pytest.raises(ValueError):
        coverage(cif)


def test_rejects_missing_fields_and_mismatched_columns():
    missing = _cif()
    del missing["_atom_site.occupancy"]
    with pytest.raises(ValueError):
        coverage(missing)

    mismatched = _cif()
    mismatched["_atom_site.occupancy"] = ["1"]
    with pytest.raises(ValueError):
        coverage(mismatched)


def test_missing_scheme_index_cannot_masquerade_as_complete_coverage():
    with pytest.raises(ValueError, match="missing declared indices"):
        coverage(_cif(declared=(1, 3), rows=[(1, 1, "C", "A"), (3, 1, "O", "A")]))
