"""Check a single saved ligand against its request and an independent SDF."""

import io
from dataclasses import dataclass

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

_MATCH_LIMIT = 4096


@dataclass(frozen=True)
class LigandMatch:
    reference: Chem.Mol
    candidate: Chem.Mol
    symmetries: tuple[tuple[int, ...], ...]
    stereo_matches: bool


def reference_ligand(sdf: bytes, smiles: str) -> Chem.Mol:
    """Require one explicit 3-D reference with the requested chemical identity."""
    records = Chem.ForwardSDMolSupplier(io.BytesIO(sdf))
    mol = next(records, None)
    if mol is None or list(records) or not mol.GetConformer().Is3D():
        raise ValueError("Expected exactly one 3-D reference molecule")
    mol = Chem.RemoveHs(mol)
    xyz = mol.GetConformer().GetPositions()
    if not np.isfinite(xyz).all() or len(np.unique(xyz, axis=0)) != len(xyz):
        raise ValueError("Invalid reference ligand coordinates")
    request = Chem.MolFromSmiles(smiles)
    if request is None or len(Chem.GetMolFrags(mol)) != 1 or Chem.MolToSmiles(request) != Chem.MolToSmiles(mol):
        raise ValueError("Ligand reference differs from the request")
    return mol


def _connectivity(mol):
    """The captured mmCIF supplies elements and positions, without bond orders."""
    graph = Chem.RWMol()
    for atom in mol.GetAtoms():
        graph.AddAtom(Chem.Atom(atom.GetAtomicNum()))
    for bond in mol.GetBonds():
        graph.AddBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), Chem.BondType.SINGLE)
    return graph.GetMol()


def match_ligand(reference: Chem.Mol, atoms: tuple) -> LigandMatch:
    """Accept an atom correspondence only up to exact chemical symmetry."""
    if len(atoms) != reference.GetNumAtoms():
        raise ValueError("Ligand atom count mismatch")
    raw = Chem.RWMol()
    coords = Chem.Conformer(len(atoms))
    for i, (_, element, xyz) in enumerate(atoms):
        raw.AddAtom(Chem.Atom(element.capitalize()))
        coords.SetAtomPosition(i, tuple(map(float, xyz)))
    raw.AddConformer(coords)
    rdDetermineBonds.DetermineConnectivity(raw)
    if raw.GetNumBonds() != reference.GetNumBonds():
        raise ValueError("Ligand connectivity mismatch")
    matches = _connectivity(raw).GetSubstructMatches(
        _connectivity(reference), uniquify=False, maxMatches=_MATCH_LIMIT + 1
    )
    if not matches:
        raise ValueError("No ligand graph correspondence")
    symmetries = reference.GetSubstructMatches(
        reference, useChirality=True, uniquify=False, maxMatches=_MATCH_LIMIT + 1
    )
    # Every exact automorphism yields a connectivity match. Additional matches
    # would assign different bond orders, charges or stereo to the same atoms.
    if len(matches) > _MATCH_LIMIT or len(matches) != len(symmetries):
        raise ValueError("Ambiguous ligand correspondence")
    candidate = Chem.Mol(reference)
    for i, j in enumerate(matches[0]):
        candidate.GetConformer().SetAtomPosition(i, coords.GetAtomPosition(j))
    Chem.AssignStereochemistryFrom3D(candidate, replaceExistingTags=True)
    return LigandMatch(reference, candidate, symmetries, candidate.HasSubstructMatch(reference, useChirality=True))
