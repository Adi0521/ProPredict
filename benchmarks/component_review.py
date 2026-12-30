"""Isolate the extra-component format restriction on processed primary-review pairs."""

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from Bio.PDB.Polypeptide import is_aa

from benchmarks.pocket_geometry import reference_pocket_mask
from benchmarks.pocket_receptor import _build_receptor, _validated_structure, parse_receptor
from benchmarks.reference_audit import iter_references
from benchmarks.reference_tiers import AUDIT_DIR


@dataclass(frozen=True)
class Component:
    chain_id: str
    name: str
    number: int
    insertion_code: str
    heavy_atoms: int
    distance: float


def probe_components(pdb: bytes, ligand_xyz: np.ndarray, *, chain_id: str, sequence: str) -> tuple[Component, ...]:
    """Return an inventory only if the protein passes with distant extras set aside.

    The supplied coordinates are heavy atoms of the paired reference ligand.
    No receptor, modified structure or eligibility decision leaves this probe.
    """
    model, residues, extras = _validated_structure(pdb, candidate=False, chain_id=chain_id, sequence=sequence)
    protein = _build_receptor(model, residues, (), chain_id, sequence)
    if not reference_pocket_mask(protein.heavy_atoms, ligand_xyz).any():
        raise ValueError("Reference ligand has no protein pocket")
    inventory = []
    for residue in extras:
        if is_aa(residue, standard=False):
            raise ValueError("Cannot set aside a possible polymer residue")
        xyz = np.array([a.coord for a in residue if a.element.upper() not in {"H", "D"}], dtype=float)
        if not len(xyz):
            raise ValueError("Extra component has no heavy atoms")
        if reference_pocket_mask((xyz,), ligand_xyz)[0]:
            raise ValueError("Extra component intersects the reference pocket")
        distance = float(np.linalg.norm(xyz[:, None, :] - ligand_xyz, axis=-1).min())
        inventory.append(
            Component(residue.parent.id, residue.resname, residue.id[1], residue.id[2].strip(), len(xyz), distance)
        )
    return tuple(inventory)


def review_archive(archive: Path):
    """Replay the two queues with processed protein and separate reference ligand files."""
    for collection, filename in (
        ("posebusters_benchmark_set", "pocket-review-tiers.csv"),
        ("astex_diverse_set", "astex-review.csv"),
    ):
        with (AUDIT_DIR / filename).open(newline="") as stream:
            queue = [r for r in csv.DictReader(stream) if r["tier"] == "primary_review"]
        pairs = iter_references(archive, [r["source_id"] for r in queue], collection=collection)
        for row, (code, pdb, xyz, _, chain, sequence) in zip(queue, pairs, strict=True):
            strict_error = probe_error = ""
            try:
                parse_receptor(pdb, candidate=False, chain_id=chain, sequence=sequence)
            except ValueError as exc:
                strict_error = str(exc)
            if row["reader_pass"] != str(not strict_error):
                raise ValueError(f"Strict control changed for {code}")
            try:
                components = probe_components(pdb, xyz, chain_id=chain, sequence=sequence)
            except ValueError as exc:
                probe_error = str(exc)
                components = ()
            yield {
                "collection": collection,
                "source_id": code,
                "strict_error": strict_error,
                "probe_error": probe_error,
                "components_set_aside": "|".join(
                    f"{c.chain_id}:{c.name}:{c.number}{c.insertion_code}:{c.heavy_atoms}:{c.distance:.3f}"
                    for c in components
                ),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    rows = list(review_archive(parser.parse_args().archive))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
