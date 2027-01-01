import numpy as np
import pytest

from benchmarks.component_review import probe_components
from benchmarks.pocket_receptor import parse_receptor


def _atom(record, serial, name, resname, chain, number, xyz, *, element=None, occupancy=1.0, altloc=" "):
    x, y, z = xyz
    element = element or name.strip()[0]
    return (
        f"{record:<6}{serial:5d} {name:>4s}{altloc}{resname:>3s} {chain}"
        f"{number:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{20.0:6.2f}          {element:>2s}  "
    )


def _protein(*, extra=()):
    atoms = [
        _atom("ATOM", 1, "N", "GLY", "A", 1, (0, 0, 0), element="N"),
        _atom("ATOM", 2, "CA", "GLY", "A", 1, (1, 0, 0), element="C"),
        _atom("ATOM", 3, "C", "GLY", "A", 1, (2, 0, 0), element="C"),
        _atom("ATOM", 4, "O", "GLY", "A", 1, (3, 0, 0), element="O"),
    ]
    return ("\n".join([*atoms, *extra, "END"]) + "\n").encode()


def _ligand(resname, number, xyz, *, chain="L", element="C", occupancy=1.0, altloc=" ", atom_name="C1"):
    return _atom(
        "HETATM",
        10 + number,
        atom_name,
        resname,
        chain,
        number,
        xyz,
        element=element,
        occupancy=occupancy,
        altloc=altloc,
    )


def test_reports_distant_nonwater_components_and_minimum_heavy_atom_distance():
    pdb = _protein(
        extra=[
            _ligand("LIG", 1, (6.01, 0, 0)),
            _ligand("LIG", 1, (8, 0, 0), atom_name="C2"),
            _ligand("FAR", 2, (9.01, 0, 0)),
            _ligand("HOH", 3, (1, 0, 0), element="O"),
        ]
    )

    components = probe_components(pdb, np.array([[0.0, 0.0, 0.0]]), chain_id="A", sequence="G")

    assert [component.name for component in components] == ["LIG", "FAR"]
    component = components[0]
    assert (component.chain_id, component.name, component.number) == ("L", "LIG", 1)
    assert component.insertion_code == ""
    assert component.heavy_atoms == 2
    assert component.distance == pytest.approx(6.01)


def test_reports_multiple_distant_nonwater_components_and_insertion_code():
    pdb = _protein(
        extra=[
            _ligand("ONE", 4, (20, 0, 0)),
            _atom("HETATM", 20, "C1", "TWO", "M", 5, (30, 0, 0))[:26]
            + "A"
            + _atom("HETATM", 20, "C1", "TWO", "M", 5, (30, 0, 0))[27:],
        ]
    )

    components = probe_components(pdb, np.array([[0.0, 0.0, 0.0]]), chain_id="A", sequence="G")

    assert [(c.chain_id, c.name, c.number, c.insertion_code) for c in components] == [
        ("L", "ONE", 4, ""),
        ("M", "TWO", 5, "A"),
    ]
    assert [c.distance for c in components] == pytest.approx([20.0, 30.0])


def test_no_components_when_structure_has_only_protein_and_water():
    pdb = _protein(extra=[_ligand("HOH", 3, (1, 0, 0), element="O")])
    assert probe_components(pdb, np.array([[0.0, 0.0, 0.0]]), chain_id="A", sequence="G") == ()


def test_reports_distant_component_on_protein_chain():
    pdb = _protein(extra=[_ligand("LIG", 2, (10, 0, 0), chain="A")])
    (component,) = probe_components(pdb, np.array([[0.0, 0.0, 0.0]]), chain_id="A", sequence="G")
    assert (component.chain_id, component.name, component.number) == ("A", "LIG", 2)
    with pytest.raises(ValueError, match="separate chain"):
        parse_receptor(pdb, candidate=True, chain_id="A", sequence="G")


def test_strict_reference_reader_still_rejects_components():
    pdb = _protein(extra=[_ligand("LIG", 1, (10, 0, 0))])
    assert probe_components(pdb, np.array([[0.0, 0.0, 0.0]]), chain_id="A", sequence="G")
    with pytest.raises(ValueError, match="protein only"):
        parse_receptor(pdb, candidate=False, chain_id="A", sequence="G")


@pytest.mark.parametrize(
    "ligand_xyz",
    [np.empty((0, 3)), np.array([1.0, 2.0, 3.0]), np.ones((2, 2)), np.array([[np.nan, 0.0, 0.0]])],
)
def test_rejects_invalid_ligand_arrays(ligand_xyz):
    with pytest.raises(ValueError):
        probe_components(_protein(), ligand_xyz, chain_id="A", sequence="G")


@pytest.mark.parametrize(
    "extra, message",
    [
        ([_ligand("LIG", 1, (5.999, 0, 0))], "intersects the reference pocket"),
        ([_ligand("LIG", 1, (6.0, 0, 0))], "intersects the reference pocket"),
        ([_ligand("MSE", 1, (10, 0, 0))], "polymer residue"),
        ([_ligand("LIG", 1, (10, 0, 0), element="H")], "no heavy atoms"),
        ([_ligand("LIG", 1, (10, 0, 0), occupancy=0.5)], "occupancy"),
        ([_ligand("LIG", 1, (10, 0, 0), altloc="A")], "alternate"),
    ],
)
def test_rejects_near_hydrogen_only_or_ambiguous_components(extra, message):
    with pytest.raises(ValueError, match=message):
        probe_components(_protein(extra=extra), np.array([[0.0, 0.0, 0.0]]), chain_id="A", sequence="G")


@pytest.mark.parametrize(
    "pdb,chain_id,sequence",
    [
        (b"", "A", "G"),
        (b"not a structure\n", "A", "G"),
        (_protein(), "A", "A"),
        (_protein(), "Z", "G"),
    ],
)
def test_propagates_strict_reader_rejections(pdb, chain_id, sequence):
    with pytest.raises(ValueError):
        probe_components(pdb, np.array([[0.0, 0.0, 0.0]]), chain_id=chain_id, sequence=sequence)


def test_rejects_an_unrelated_ligand_coordinate_frame():
    with pytest.raises(ValueError, match="no protein pocket"):
        probe_components(_protein(), np.array([[100.0, 0, 0]]), chain_id="A", sequence="G")


def test_one_close_atom_in_a_later_component_blocks_the_entire_inventory():
    pdb = _protein(extra=[_ligand("LIG", 1, (50, 0, 0)), _ligand("LIG", 2, (10, 0, 0))])
    with pytest.raises(ValueError, match="intersects"):
        probe_components(pdb, np.array([[0.0, 0, 0], [4.0, 0, 0]]), chain_id="A", sequence="G")
