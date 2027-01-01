import pytest

from benchmarks.reference_assemblies import assembly_info


def _cif(*, operation_ids=("1",), translations=(0,), members="A,B", expression=None, count=None):
    expression = expression if expression is not None else ",".join(operation_ids)
    count = count if count is not None else str(len(operation_ids))
    cif = {
        "_pdbx_struct_assembly.id": ["1"],
        "_pdbx_struct_assembly.details": ["author_defined_assembly"],
        "_pdbx_struct_assembly.oligomeric_count": [count],
        "_pdbx_struct_assembly_gen.assembly_id": ["1"],
        "_pdbx_struct_assembly_gen.asym_id_list": [members],
        "_pdbx_struct_assembly_gen.oper_expression": [expression],
        "_pdbx_struct_oper_list.id": list(operation_ids),
    }
    matrix = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    for i in range(3):
        for j in range(3):
            cif[f"_pdbx_struct_oper_list.matrix[{i + 1}][{j + 1}]"] = [str(matrix[i][j]) for _ in operation_ids]
    for i in range(3):
        cif[f"_pdbx_struct_oper_list.vector[{i + 1}]"] = [str(v) for v in translations]
    return cif


def test_single_operation_assembly():
    assert assembly_info(_cif(), "1", "A", "B") == (1, "author_defined_assembly", ("1",))


def test_two_distinct_operations_with_distinct_rigid_transforms():
    cif = _cif(operation_ids=("1", "2"), translations=(0, 4))

    assert assembly_info(cif, "1", "A", "B") == (2, "author_defined_assembly", ("1", "2"))


@pytest.mark.parametrize("members", ["A", "B", "A,C"])
def test_rejects_missing_or_mismatched_protein_and_ligand_chains(members):
    with pytest.raises(ValueError):
        assembly_info(_cif(members=members), "1", "A", "B")


@pytest.mark.parametrize(
    "cif",
    [
        _cif(expression="9"),
        _cif(operation_ids=("1",), expression="1,1"),
        _cif(operation_ids=("1", "2"), translations=(0, 0)),
        _cif(operation_ids=("1",), count="2"),
        _cif(expression="(1-2)"),
    ],
)
def test_rejects_unknown_duplicate_repeated_count_mismatch_and_compound_operations(cif):
    with pytest.raises(ValueError):
        assembly_info(cif, "1", "A", "B")


@pytest.mark.parametrize("bad", ["nan", "2"])
def test_rejects_nonfinite_or_nonrigid_transforms(bad):
    cif = _cif()
    cif["_pdbx_struct_oper_list.matrix[1][1]"][0] = bad

    with pytest.raises(ValueError):
        assembly_info(cif, "1", "A", "B")


def test_all_blocked_systems_are_multi_copy_with_existing_separate_monomers():
    import csv
    from collections import Counter
    from pathlib import Path

    root = Path(__file__).parents[1] / "Process"

    def read(name):
        with (root / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    ledger = {r["system_id"]: r for r in read("plinder-review.csv") + read("plinder-pinned-revisions.csv")}
    rows = read("pocket-reference-assemblies.csv")
    assert len(rows) == len({r["system_id"] for r in rows}) == 67
    assert {r["system_id"] for r in rows} == {
        k for k, r in ledger.items() if r["blocking_reasons"] == "assembly_operations"
    }
    assert Counter(r["protein_copies"] for r in rows) == {"2": 54, "3": 9, "4": 4}
    assert len({r["monomer_id"] for r in rows}) == 31
    for r in rows:
        monomer = ledger[r["monomer_id"]]
        assert r["monomer_id"] != r["system_id"]
        assert monomer["entry_pdb_id"] == ledger[r["system_id"]]["entry_pdb_id"]
        assert monomer["source_tier"] == r["monomer_tier"]
