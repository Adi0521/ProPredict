"""Resolve the original c0 review packet to archived source annotations, offline."""

import argparse
from itertools import product
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFMCS

from benchmarks.ligand_series import ROOT
from benchmarks.plinder_review import _read_source
from benchmarks.pocket_c0_trial import trials
from benchmarks.pocket_ligand_crossings import path_report, replay
from benchmarks.screen_cache import file_digest
from benchmarks.screen_evidence import resolve_files


def expand(paths, table, assignment):
    """Expand score-node pairs once to all and only the selected record pairs."""
    if not table.index.is_unique or set(assignment) - set(table.index):
        raise ValueError("invalid selected IDs")
    selected = table.loc[sorted(assignment)].copy()
    selected["pool"] = selected.index.map(assignment)
    seen = set()
    rows = []
    for i, row in enumerate(paths.itertuples(), 1):
        path = list(map(int, row.node_path.split("|")))
        a, b = path[0], path[-1]
        if (
            row.cluster != "c0"
            or row.steps != len(path) - 1
            or row.steps < 2
            or not (row.steps == 2 or row.connected_65)
        ):
            raise ValueError("outside original focus")
        if a >= b or (a, b) in seen or row.pool_a == row.pool_b:
            raise ValueError("invalid or repeated node pair")
        seen.add((a, b))
        sides = []
        for node, code, pool in ((a, row.ccd_a, row.pool_a), (b, row.ccd_b, row.pool_b)):
            subset = selected[selected.node.eq(node)]
            if set(subset.ligand_50) != {"c0"} or set(subset.pool) != {pool} or set(subset.ligand_ccd_code) != {code}:
                raise ValueError("endpoint identity mismatch")
            sides.append(subset.index)
        if len(sides[0]) * len(sides[1]) != row.row_pairs:
            raise ValueError("record count mismatch")
        for left, right in product(*sides):
            rows.append(dict(pair_id=f"C{i:02d}", node_a=a, node_b=b, system_a=left, system_b=right))
    return pd.DataFrame(rows)


def source_record(root, row):
    row = row._replace(
        source_mmcif_major_revision=int(row.source_mmcif_major_revision),
        source_mmcif_minor_revision=int(row.source_mmcif_minor_revision),
    )
    path, _ = resolve_files(root, row)
    if not row.deposit_sha256 or file_digest(path) != row.deposit_sha256:
        raise ValueError("different source deposit")
    cif = _read_source(path)
    if (
        cif["_entry.id"] != [row.entry_pdb_id.upper()]
        or int(cif["_pdbx_audit_revision_history.major_revision"][-1]) != int(row.source_mmcif_major_revision)
        or int(cif["_pdbx_audit_revision_history.minor_revision"][-1]) != int(row.source_mmcif_minor_revision)
    ):
        raise ValueError("different deposit identity")
    codes = {
        c
        for chain, c in zip(cif["_atom_site.label_asym_id"], cif["_atom_site.label_comp_id"], strict=True)
        if chain == row.ligand_asym_id
    }
    if codes != {row.ligand_ccd_code} or cif["_chem_comp.id"].count(row.ligand_ccd_code) != 1:
        raise ValueError("ambiguous deposited ligand")
    idx = cif["_chem_comp.id"].index(row.ligand_ccd_code)
    doi = cif.get("_citation.pdbx_database_id_DOI", ["?"])[0]
    return dict(
        system_id=row.Index,
        entry=row.entry_pdb_id.upper(),
        node=row.node,
        ccd=row.ligand_ccd_code,
        component=" ".join(cif["_chem_comp.name"][idx].split()),
        component_type=cif["_chem_comp.type"][idx],
        title=" ".join(cif["_struct.title"][0].split()),
        first_doi="" if doi in ("?", ".") else doi.lower(),
        deposit_sha256=row.deposit_sha256,
    )


def packet(root, data):
    _, table, assignment, _, _ = data
    paths = path_report(root, *data)
    focus = paths[paths.cluster.eq("c0") & (paths.steps.eq(2) | paths.connected_65)].sort_values(["steps", "node_path"])
    if focus.to_csv(index=False, float_format="%.6f").encode() != (ROOT / "pocket-ligand-c0-review.csv").read_bytes():
        raise ValueError("different focus list")
    pairs = expand(focus, table, assignment)
    ids = sorted(set(pairs.system_a) | set(pairs.system_b))
    sources = pd.DataFrame(source_record(root, r) for r in table.loc[ids].itertuples())
    return pairs, sources


def overlap(mol_a, mol_b):
    """Count atoms in a connected common graph without treating this as a series call."""
    result = rdFMCS.FindMCS(
        [mol_a, mol_b],
        maximizeBonds=False,
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareOrderExact,
        timeout=10,
    )
    if result.canceled:
        raise ValueError("incomplete common graph calculation")
    return result.numAtoms


def structure_table(root, table, pairs, sources):
    source = sources.set_index("system_id", verify_integrity=True)
    molecules = {}
    for row in table.loc[source.index].itertuples():
        _, path = resolve_files(
            root,
            row._replace(
                source_mmcif_major_revision=int(row.source_mmcif_major_revision),
                source_mmcif_minor_revision=int(row.source_mmcif_minor_revision),
            ),
        )
        if not row.ligand_sha256 or file_digest(path) != row.ligand_sha256:
            raise ValueError("different ligand file")
        mol = Chem.MolFromMolBlock(path.read_text())
        if mol is None or mol.GetNumHeavyAtoms() != int(row.ligand_num_heavy_atoms):
            raise ValueError("invalid ligand graph")
        molecules[row.Index] = mol
    for pair_id, group in pairs.groupby("pair_id"):
        info = {"pair_id": pair_id, "record_pairs": len(group)}
        for side in ("a", "b"):
            subset = source.loc[group["system_" + side].unique()]
            (info["ccd_" + side],) = subset.ccd.unique()
            info["entries_" + side] = "|".join(sorted(set(subset.entry)))
            (info["atoms_" + side],) = {molecules[k].GetNumHeavyAtoms() for k in subset.index}
        counts = [overlap(molecules[r.system_a], molecules[r.system_b]) for r in group.itertuples()]
        yield dict(**info, common_min=min(counts), common_max=max(counts))


def validate_evidence(structures, calls):
    """Require exactly one reasoned annotation for each ordered pair in the frozen ledger."""
    ids = ["pair_id", "ccd_a", "ccd_b"]
    if any(t.pair_id.duplicated().any() for t in (structures, calls)) or not structures[ids].equals(calls[ids]):
        raise ValueError("evidence coverage or endpoint mismatch")
    if (
        not calls.evidence.isin(["core", "feature", "limited"]).all()
        or not calls.reason.fillna("").str.strip().ne("").all()
    ):
        raise ValueError("missing or unknown evidence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = replay(args.root)
    pairs, sources = packet(args.root, data)
    structures = pd.DataFrame(structure_table(args.root, data[1], pairs, sources))
    calls = pd.read_csv(ROOT / "pocket-c0-evidence.csv", keep_default_na=False)
    validate_evidence(structures, calls)
    report = pd.DataFrame(trials(data, pairs, calls)).convert_dtypes()
    args.output.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.output / "pocket-c0-trials.csv", index=False)
    pairs.to_csv(args.output / "pocket-c0-pairs.csv", index=False)
    sources.to_csv(args.output / "pocket-c0-sources.csv", index=False)
    structures.to_csv(args.output / "pocket-c0-structures.csv", index=False)


if __name__ == "__main__":
    main()
