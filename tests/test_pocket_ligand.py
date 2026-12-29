import numpy as np
import pytest

pytest.importorskip("rdkit")
from rdkit import Chem  # noqa: E402

from benchmarks.pocket_ligand import match_ligand, reference_ligand  # noqa: E402


def molecule(smiles, xyz):
    mol = Chem.MolFromSmiles(smiles)
    conf = Chem.Conformer(len(xyz))
    for i, point in enumerate(xyz):
        conf.SetAtomPosition(i, point)
    mol.AddConformer(conf)
    return mol


def atoms(mol):
    return tuple(
        (str(i), atom.GetSymbol(), xyz)
        for i, (atom, xyz) in enumerate(zip(mol.GetAtoms(), mol.GetConformer().GetPositions(), strict=True))
    )


@pytest.fixture
def ethanol():
    return molecule("CCO", [(0, 0, 1), (1.5, 0, 1), (2.0, 1.3, 1)])


def test_sdf_requires_one_matching_molecule(ethanol):
    data = (Chem.MolToMolBlock(ethanol) + "$$$$\n").encode()
    assert reference_ligand(data, "OCC").GetNumAtoms() == 3
    for bad_data, smiles in [(data * 2, "CCO"), (data, "COC"), (b"", "CCO")]:
        with pytest.raises(ValueError):
            reference_ligand(bad_data, smiles)


def test_reordered_coordinates_are_preserved(ethanol):
    shifted = tuple((name, symbol, xyz + 3) for name, symbol, xyz in reversed(atoms(ethanol)))
    match = match_ligand(ethanol, shifted)
    assert match.stereo_matches
    assert len(match.symmetries) == 1
    np.testing.assert_allclose(match.candidate.GetConformer().GetPositions(), ethanol.GetConformer().GetPositions() + 3)


def test_symmetry_and_ambiguous_bond_order():
    propane = molecule("CCC", [(0, 0, 1), (1.5, 0, 1), (2.0, 1.4, 1)])
    assert len(match_ligand(propane, atoms(propane)).symmetries) == 2
    acid = molecule("OC=O", [(0, 0, 1), (1.3, 0, 1), (1.9, 1.04, 1)])
    with pytest.raises(ValueError, match="Ambiguous"):
        match_ligand(acid, atoms(acid))


def test_truncated_disconnected_and_wrong_elements_are_rejected(ethanol):
    full = atoms(ethanol)
    for bad in (full[:2], full[:2] + (("O", "O", [24, 0, 0]),), full[:2] + (("N", "N", full[-1][2]),)):
        with pytest.raises(ValueError):
            match_ligand(ethanol, bad)


def test_mirrored_stereo_is_not_assumed_from_template():
    ligand = molecule("F[C@](Cl)(Br)I", [(0.8, 0.8, 0.8), (0, 0, 0), (1, -1, -1), (-1, 1, -1), (-1.2, -1.2, 1.2)])
    reflected = tuple((name, element, -xyz) for name, element, xyz in atoms(ligand))
    assert match_ligand(ligand, atoms(ligand)).stereo_matches != match_ligand(ligand, reflected).stereo_matches
