"""Strict local structure loading for pocket geometry evaluation."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from io import StringIO

import numpy as np
from Bio import BiopythonWarning
from Bio.PDB import PDBIO, MMCIFParser, PDBParser, Select
from Bio.PDB.ic_data import residue_atom_bond_state
from Bio.PDB.PDBExceptions import PDBIOException
from Bio.PDB.Polypeptide import is_aa
from Bio.SeqUtils import seq1


@dataclass(frozen=True)
class Receptor:
    """Parsed protein receptor and, for candidates, one ligand's heavy atoms."""

    backbone: np.ndarray
    heavy_atoms: tuple[np.ndarray, ...]
    pdb_block: str
    ligand_atoms: tuple[tuple[str, str, np.ndarray], ...]
    incomplete_sidechains: tuple[int, ...] = ()


_BACKBONE = ("N", "CA", "C", "O")
_WATER_NAMES = {"HOH", "WAT", "DOD"}


def _parse(data: bytes):
    if not isinstance(data, bytes) or not data.strip():
        raise ValueError("structure data must be nonempty bytes")
    try:
        text = data.decode("utf-8")
        with warnings.catch_warnings():
            warnings.simplefilter("error", BiopythonWarning)
            if text.lstrip().startswith("data_"):
                structure = MMCIFParser(QUIET=False, auth_chains=True, auth_residues=True).get_structure(
                    "input", StringIO(text)
                )
            else:
                # Bio.PDB warns on an unpadded terminal END record.
                if text.rstrip().splitlines()[-1].strip() == "END":
                    text = "\n".join(text.rstrip().splitlines()[:-1]) + "\n"
                structure = PDBParser(QUIET=False, PERMISSIVE=False).get_structure("input", StringIO(text))
        models = list(structure.get_models())
        if len(models) != 1:
            raise ValueError("structure must contain exactly one model")
        return models[0]
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("malformed PDB or mmCIF structure") from exc


def _protein_residues(chain):
    residues = []
    for residue in chain:
        if residue.id[0] == " " and is_aa(residue, standard=False):
            residues.append(residue)
    return residues


class _ProteinOnly(Select):
    def __init__(self, chain_id: str):
        self.chain_id = chain_id

    def accept_chain(self, chain):
        return chain.id == self.chain_id

    def accept_residue(self, residue):
        return residue.id[0] == " " and is_aa(residue, standard=False)

    def accept_atom(self, atom):
        return atom.element.upper() not in {"H", "D"}


def parse_receptor(data: bytes, *, candidate: bool, chain_id: str, sequence: str) -> Receptor:
    """Parse one exact-sequence protein chain and optional single candidate ligand.

    Input is a local PDB or mmCIF byte string. Residue numbers may start anywhere,
    but must be consecutive and have no insertion codes. Protein chains must match
    the supplied chain ID; candidate ligand heavy atoms are read from one separate
    non-water hetero residue.
    """
    model, residues, hetero = _validated_structure(data, candidate=candidate, chain_id=chain_id, sequence=sequence)
    if not candidate and hetero:
        raise ValueError("Reference must contain protein only")
    if candidate and (len(hetero) != 1 or hetero[0].get_parent().id == chain_id):
        raise ValueError("Expected one ligand on a separate chain")
    return _build_receptor(model, residues, hetero, chain_id, sequence)


def parse_mapped_reference(data: bytes, *, deposit: dict, chain_id: str, sequence: str) -> Receptor:
    """Read a curated reference using the corresponding pinned deposit for numbering only.

    The caller must establish provenance and supply the independently curated sequence.
    No alternate, occupancy, component, or coordinate check is relaxed.
    """
    from benchmarks.reference_positions import position_map

    positions = position_map(deposit)
    model, residues, extras = _validated_structure(
        data, candidate=False, chain_id=chain_id, sequence=sequence, positions=positions
    )
    if extras:
        raise ValueError("Reference must contain protein only")
    return _build_receptor(model, residues, (), chain_id, sequence, positions=positions)


def _validated_structure(data: bytes, *, candidate: bool, chain_id: str, sequence: str, positions=None):
    """Validate all atoms, including components that an offline review might set aside."""
    if not isinstance(candidate, bool) or not isinstance(chain_id, str) or not chain_id:
        raise ValueError("candidate must be boolean and chain_id must be nonempty")
    if not isinstance(sequence, str) or not sequence or sequence != sequence.upper():
        raise ValueError("sequence must be a nonempty uppercase protein sequence")
    model = _parse(data)
    chains = list(model.get_chains())
    protein_chains = [(chain, _protein_residues(chain)) for chain in chains]
    protein_chains = [(chain, residues) for chain, residues in protein_chains if residues]
    if len(protein_chains) != 1 or protein_chains[0][0].id != chain_id:
        raise ValueError("structure must contain exactly the requested single protein chain")
    _, residues = protein_chains[0]
    hetero = []
    for residue in model.get_residues():
        if residue.resname in _WATER_NAMES:
            continue
        if residue.id[0] != " ":
            hetero.append(residue)
        elif not is_aa(residue, standard=True):
            raise ValueError("Unsupported polymer residue")
        elif residue.id[2] != " " and (candidate or positions is None):
            raise ValueError("Protein residue insertion codes are unsupported")
        if residue.is_disordered() == 2:
            raise ValueError("Ambiguous residue")
        for atom in residue:
            if atom.is_disordered() or atom.get_altloc().strip():
                raise ValueError("Unsupported alternate atom location")
            if atom.get_occupancy() != 1.0:
                raise ValueError("Incomplete atom occupancy")
            if not np.isfinite(atom.coord).all():
                raise ValueError("Nonfinite atom coordinates")
    return model, residues, hetero


def _build_receptor(model, residues, ligand_residues, chain_id: str, sequence: str, *, positions=None) -> Receptor:
    if positions is None:
        numbers = [residue.id[1] for residue in residues]
    else:
        from benchmarks.reference_positions import check_order

        check_order(residues, positions)
        numbers = [p[0] for p in positions]
    if any(right != left + 1 for left, right in zip(numbers, numbers[1:], strict=False)):
        raise ValueError("protein residue numbering must be contiguous")
    observed = "".join(seq1(residue.resname, custom_map={}) for residue in residues)
    if observed != sequence:
        raise ValueError("observed protein sequence does not exactly match sequence")

    backbone_rows = []
    heavy_atoms = []
    incomplete = []
    for index, residue in enumerate(residues):
        atoms = {atom.name: atom for atom in residue}
        if any(name not in atoms for name in _BACKBONE):
            raise ValueError("every protein residue must have complete N, CA, C, O backbone")
        code = observed[index]
        expected = set(residue_atom_bond_state.get(code, {}))
        if code != "G":
            expected.add("CB")
        if not expected.issubset(atoms):
            incomplete.append(index)
        if any(atoms[name].element.upper() != name[0] for name in set(_BACKBONE).union(expected) if name in atoms):
            raise ValueError("Unexpected protein atom element")
        backbone_rows.append(np.stack([atoms[name].coord for name in _BACKBONE]))
        heavy = [atom.coord.copy() for atom in residue if atom.element.upper() not in {"H", "D"}]
        if not heavy:
            raise ValueError("protein residue has no heavy atoms")
        heavy_atoms.append(np.asarray(heavy, dtype=float))
    backbone = np.asarray(backbone_rows, dtype=float)
    ligand_atoms = tuple(
        (atom.name, atom.element.upper(), atom.coord.copy())
        for residue in ligand_residues
        for atom in residue
        if atom.element.upper() not in {"H", "D"}
    )
    if ligand_residues and not ligand_atoms:
        raise ValueError("Missing ligand heavy atoms")

    io = PDBIO()
    io.set_structure(model)
    output = StringIO()
    try:
        io.save(output, select=_ProteinOnly(chain_id), write_end=False)
    except PDBIOException as exc:
        raise ValueError("Cannot represent the receptor as a PDB") from exc
    return Receptor(backbone, tuple(heavy_atoms), output.getvalue(), ligand_atoms, tuple(incomplete))
