"""Compare an immutable PoseBusters review queue with local wwPDB coordinate files."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from benchmarks.deposit_coverage import coverage
from benchmarks.pocket_receptor import _WATER_NAMES, _parse
from benchmarks.reference_audit import ARCHIVE_SHA256


@dataclass(frozen=True)
class Site:
    element: str
    xyz: tuple[float, float, float]
    occupancy: float
    alt: str


def _sites(cif):
    fields = "auth_asym_id auth_seq_id pdbx_PDB_ins_code auth_comp_id auth_atom_id type_symbol Cartn_x Cartn_y Cartn_z occupancy label_alt_id"
    if set(cif["_atom_site.pdbx_PDB_model_num"]) != {"1"}:
        raise ValueError("Single model required")
    sites = defaultdict(list)
    for row in zip(*(cif["_atom_site." + k] for k in fields.split()), strict=True):
        chain, number, insertion, residue, name, element, x, y, z, occ, alt = row
        if element.upper() in {"H", "D"} or residue in _WATER_NAMES:
            continue
        key = (chain, int(number), "" if insertion in {".", "?"} else insertion, residue, name)
        xyz = (float(x), float(y), float(z))
        if not all(np.isfinite((*xyz, float(occ)))):
            raise ValueError("Nonfinite deposited value")
        sites[key].append(Site(element.upper(), xyz, float(occ), "" if alt in {".", "?"} else alt))
    return sites


def _matches(site, element, xyz):
    return site.element == element and all(abs(a - float(b)) <= 0.002 for a, b in zip(site.xyz, xyz, strict=True))


def compare_receptor(pdb: bytes, sites: dict, *, chain_alias: tuple[str, str] | None = None) -> dict:
    """Match author IDs, atom identity and position before attributing occupancy."""
    counts = Counter()
    for chain in _parse(pdb):
        for residue in chain.get_unpacked_list():
            if residue.resname in _WATER_NAMES:
                continue
            kind, number, ins = residue.id
            for atom in residue.get_unpacked_list():
                if atom.element in {"H", "D"}:
                    continue
                author = chain.id
                if chain_alias and author == chain_alias[0] and kind == " ":
                    author = chain_alias[1]
                    counts["chain_alias_atoms"] += 1
                key = (author, number, ins.strip(), residue.resname, atom.name)
                source = sites.get(key, ())
                matches = [s for s in source if _matches(s, atom.element, atom.coord)]
                # Several alternatives can have identical printed coordinates.
                # The PDB occupancy field has only two decimals. Allow half a
                # printed unit, but never break a tie arbitrarily.
                compatible = [s for s in matches if abs(s.occupancy - atom.occupancy) <= 0.0050001]
                unique = len(matches) == 1
                if kind != " ":
                    counts["hetero_atoms"] += 1
                    counts["hetero_unmatched"] += not unique
                    continue
                counts["protein_atoms"] += 1
                counts["position_not_unique"] += not unique
                if atom.occupancy == 1:
                    continue
                counts["partial"] += 1
                if len(compatible) != 1:
                    counts["unverified"] += 1
                    continue
                site = compatible[0]
                counts["rounded"] += abs(site.occupancy - atom.occupancy) > 0.0001
                counts["occupancy_disambiguated"] += not unique
                if site.occupancy == 0:
                    counts["zero"] += 1
                elif not site.alt:
                    counts["no_alt"] += 1
                elif len({s.alt for s in source if s.alt}) < 2:
                    counts["single_alt"] += 1
                else:
                    counts["multiple_alt"] += 1
                    if abs(sum(s.occupancy for s in source) - 1) < 0.0001:
                        counts["sum_one"] += 1
    return {
        key: counts[key]
        for key in (
            "protein_atoms",
            "chain_alias_atoms",
            "position_not_unique",
            "rounded",
            "occupancy_disambiguated",
            "partial",
            "unverified",
            "zero",
            "no_alt",
            "single_alt",
            "multiple_alt",
            "sum_one",
            "hetero_atoms",
            "hetero_unmatched",
        )
    }


def compare_ligand(sdf: bytes, code: str, sites: dict) -> dict:
    """SDF lacks author atom IDs. Check positions and elements without inferring chemical identity."""
    from rdkit import Chem

    mol = Chem.MolFromMolBlock(sdf.decode())
    if mol is None or not mol.GetConformer().Is3D():
        raise ValueError("Expected a single archived 3D ligand")
    atoms = [s for k, group in sites.items() if k[3] == code for s in group]
    used = set()
    for atom, xyz in zip(mol.GetAtoms(), mol.GetConformer().GetPositions(), strict=True):
        if atom.GetAtomicNum() == 1:
            continue
        found = [i for i, s in enumerate(atoms) if _matches(s, atom.GetSymbol().upper(), xyz)]
        if len(found) == 1:
            used.add(found[0])
    complete = len(used) == mol.GetNumHeavyAtoms()
    return dict(
        ligand_atoms=mol.GetNumHeavyAtoms(),
        ligand_matched=len(used),
        ligand_partial=any(atoms[i].occupancy != 1 for i in used) if complete else None,
        ligand_alt=any(atoms[i].alt for i in used) if complete else None,
    )


def compare_file(path: Path, source_id: str, pdb: bytes, sdf: bytes):
    entry, code = source_id.split("_")
    raw = gzip.decompress(path.read_bytes())
    cif = MMCIF2Dict(io.StringIO(raw.decode()))
    if cif["_entry.id"] != [entry]:
        raise ValueError(f"Wrong deposit for {source_id}")
    sites = _sites(cif)
    # PDB chain identifiers are one character wide. Accept only the sole
    # polymer author chain, and still verify every atom's ID and position.
    author_chains = set(cif["_pdbx_poly_seq_scheme.pdb_strand_id"])
    alias = None
    if len(author_chains) == 1:
        author = next(iter(author_chains))
        if len(author) > 1:
            alias = (author[0], author)
    return {
        "source_id": source_id,
        "file": path.name,
        "major": cif["_pdbx_audit_revision_history.major_revision"][-1],
        "revision": cif["_pdbx_audit_revision_history.revision_date"][-1],
        "sha256": hashlib.sha256(raw).hexdigest(),
        **coverage(cif),
        **compare_receptor(pdb, sites, chain_alias=alias),
        **compare_ligand(sdf, code, sites),
    }


def audit(archive: Path, queue: Path, directory: Path):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Wrong benchmark archive")
    with queue.open(newline="") as f:
        codes = [row["source_id"] for row in csv.DictReader(f)]
    with ZipFile(archive) as z:
        available = set(z.read("posebusters_benchmark_set_ids.txt").decode().splitlines())
        if not codes or len(codes) != len(set(codes)) or not set(codes) <= available:
            raise ValueError("Invalid reference queue")
        for code in codes:
            prefix = f"posebusters_benchmark_set/{code}/{code}"
            pdb = z.read(prefix + "_protein.pdb")
            sdf = z.read(prefix + "_ligand.sdf")
            entry = code.split("_")[0]
            current = compare_file(directory / f"{entry}.cif.gz", code, pdb, sdf)
            yield current
            if current["major"] != "1":
                previous = list(directory.glob(f"pdb_0000{entry.lower()}_xyz_v1-*.cif.gz"))
                if len(previous) != 1:
                    raise ValueError(f"Expected one earlier major version for {entry}")
                original = compare_file(previous[0], code, pdb, sdf)
                if original["major"] != "1":
                    raise ValueError(f"Incorrect major version for {entry}")
                yield original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("queue", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    rows = list(audit(args.archive, args.queue, args.directory))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
