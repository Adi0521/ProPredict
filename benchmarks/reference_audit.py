"""Report overlapping data-quality flags in archived monomers. Never assign eligibility."""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from Bio.PDB.Polypeptide import is_aa
from Bio.SeqUtils import seq1

from benchmarks.pocket_geometry import reference_pocket_mask
from benchmarks.pocket_receptor import _BACKBONE, _WATER_NAMES, _parse, parse_receptor

ARCHIVE_SHA256 = "495a8f432ee5612c0dfa3cc582829f112bfca3c29dddc2db2c3a8dc7609e721c"


def inspect_receptor(pdb: bytes, ligand_xyz: np.ndarray) -> dict[str, bool]:
    """Count every observed issue, even when the strict reader stops at the first."""
    return _inspect_model(_parse(pdb), ligand_xyz)


def _inspect_model(model, ligand_xyz: np.ndarray) -> dict[str, bool]:
    flags = dict.fromkeys(
        (
            "pocket_partial",
            "backbone_partial",
            "distant_sidechain_partial",
            "extra_hetero",
            "numbering_gap",
            "alternate_location",
            "incomplete_backbone",
            "nonstandard_residue",
            "insertion_code",
            "zero_occupancy",
            "pocket_hetero",
            "hydrogen_only_hetero",
        ),
        False,
    )
    previous = None
    for chain in model:
        for residue in chain.get_unpacked_list():
            if residue.resname in _WATER_NAMES:
                continue
            atoms = [a for a in residue.get_unpacked_list() if a.element not in {"H", "D"}]
            if not atoms and residue.id[0] != " ":
                flags["extra_hetero"] = True
                flags["hydrogen_only_hetero"] = True
                continue
            if not atoms:
                raise ValueError("Residue without heavy atoms")
            xyz = np.array([a.coord for a in atoms], dtype=float)
            if not np.isfinite(xyz).all():
                raise ValueError("Nonfinite coordinates")
            near = bool(reference_pocket_mask((xyz,), ligand_xyz)[0])
            if residue.id[0] != " ":
                flags["extra_hetero"] = True
                flags["pocket_hetero"] |= near
                continue
            if previous is not None:
                if previous[0] != chain.id:
                    raise ValueError("Audit expects one protein chain")
                flags["numbering_gap"] |= residue.id[1] != previous[1] + 1
            previous = (chain.id, residue.id[1])
            flags["nonstandard_residue"] |= not is_aa(residue, standard=True)
            flags["insertion_code"] |= bool(residue.id[2].strip())
            flags["incomplete_backbone"] |= not set(_BACKBONE).issubset(a.name for a in atoms)
            for atom in atoms:
                flags["alternate_location"] |= bool(atom.get_altloc().strip())
                if atom.occupancy != 1:
                    flags["zero_occupancy"] |= atom.occupancy == 0
                    flags["pocket_partial"] |= near
                    flags["backbone_partial"] |= atom.name in _BACKBONE
                    flags["distant_sidechain_partial"] |= not near and atom.name not in _BACKBONE
    if previous is None:
        raise ValueError("Missing protein chain")
    return flags


def iter_references(archive: Path, codes: list[str], *, collection: str):
    """Load pinned archive pairs with observed chain and sequence for format controls only."""
    if collection not in {"posebusters_benchmark_set", "astex_diverse_set"}:
        raise ValueError("Unknown archive collection")
    if not codes or len(codes) != len(set(codes)):
        raise ValueError("Expected a nonempty queue of distinct records")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Unexpected PoseBusters archive digest")
    from rdkit import Chem

    with ZipFile(archive) as source:
        available = set(source.read(f"{collection}_ids.txt").decode().splitlines())
        for code in codes:
            if code not in available:
                raise ValueError(f"Unknown source ID {code}")
            prefix = f"{collection}/{code}/{code}"
            pdb = source.read(prefix + "_protein.pdb")
            mol = Chem.MolFromMolBlock(source.read(prefix + "_ligand.sdf").decode())
            if mol is None or not mol.GetConformer().Is3D():
                raise ValueError(f"Invalid ligand file for {code}")
            coords = Chem.RemoveHs(mol).GetConformer().GetPositions()
            model = _parse(pdb)
            residues = [r for r in model.get_residues() if r.id[0] == " " and is_aa(r)]
            if not residues:
                raise ValueError(f"No protein residues for {code}")
            # Format control only. The observed sequence cannot independently
            # verify missing terminal residues, a construct or request identity.
            sequence = "".join(seq1(r.resname) for r in residues)
            yield code, pdb, coords, model, residues[0].parent.id, sequence


def audit_archive(archive: Path, codes: list[str], *, collection: str = "posebusters_benchmark_set") -> list[dict]:
    """Reproduce the strict format control and retain the entire supplied review queue."""
    rows = []
    for code, pdb, coords, model, chain_id, sequence in iter_references(archive, codes, collection=collection):
        flags = _inspect_model(model, coords)
        try:
            parse_receptor(pdb, candidate=False, chain_id=chain_id, sequence=sequence)
            reason = ""
        except ValueError as exc:
            reason = str(exc)
        rows.append({"source_id": code, "first_rejection": reason, **flags})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("queue", type=Path, help="CSV containing a source_id column")
    args = parser.parse_args()
    with args.queue.open(newline="") as stream:
        codes = [row["source_id"] for row in csv.DictReader(stream)]
    rows = audit_archive(args.archive, codes)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
