import pytest

pytest.importorskip("rdkit")
pytest.importorskip("pyarrow")
pytest.importorskip("pandas")
from benchmarks.foldbench_review import SITE_COLUMNS, check_native  # noqa: E402


def _sites(ligand="B . LIG C1 C . 1 4 5 6"):
    rows = ["A 1 ALA CA C . 1 1 2 3", ligand, "B . LIG H1 H . 1 4 4 6"]
    return {
        "_atom_site." + name: list(column)
        for name, column in zip(SITE_COLUMNS, zip(*(r.split() for r in rows), strict=True), strict=True)
    }


def test_native_rounding_allowed_in_original_frame():
    assert check_native(_sites("B . LIG C1 C . 1 4.001 5 6"), _sites(), "A", "B", "LIG") == [1, 1]


@pytest.mark.parametrize(
    "ligand",
    [
        "B . LIG C1 C . 1 4.003 5 6",
        "B . LIG C1 C . 0.5 4 5 6",
        "B . LIG C1 C A 1 4 5 6",
        "D . LIG C1 C . 1 4 5 6",
    ],
)
def test_native_evidence_cannot_be_substituted(ligand):
    with pytest.raises(ValueError, match="mismatch"):
        check_native(_sites(ligand), _sites(), "A", "B", "LIG")


def test_native_rejects_wrong_component_and_duplicate_keys():
    with pytest.raises(ValueError, match="component"):
        check_native(_sites(), _sites(), "A", "B", "XYZ")
    with pytest.raises(ValueError, match="ambiguous"):
        check_native({k: v + v for k, v in _sites().items()}, _sites(), "A", "B", "LIG")
