"""Distinguish verified multi-copy assemblies from unparsed assembly expressions."""

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np


def _rows(cif, category, fields):
    return zip(*(cif[f"_{category}.{k}"] for k in fields), strict=True)


def assembly_info(cif, assembly, protein, ligand):
    """Validate the single-generator, explicit operation lists used by this queue."""
    declarations = [
        (details, int(count))
        for key, details, count in _rows(cif, "pdbx_struct_assembly", ["id", "details", "oligomeric_count"])
        if key == assembly
    ]
    generators = [
        (expression, [label.strip() for label in members.split(",")])
        for key, members, expression in _rows(
            cif, "pdbx_struct_assembly_gen", ["assembly_id", "asym_id_list", "oper_expression"]
        )
        if key == assembly
    ]
    if len(declarations) != 1 or len(generators) != 1:
        raise ValueError("expected one assembly declaration and generator")
    (details, count), (expression, members) = declarations[0], generators[0]
    if protein == ligand or members.count(protein) != 1 or members.count(ligand) != 1:
        raise ValueError("ambiguous protein or ligand membership")
    if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", expression):
        raise ValueError("unsupported assembly expression")
    ids = tuple(expression.split(","))
    if count != len(ids) or count != len(set(ids)):
        raise ValueError("inconsistent assembly copy count")

    fields = ["id", *(f"matrix[{i}][{j}]" for i in range(1, 4) for j in range(1, 4))]
    fields.extend(f"vector[{i}]" for i in range(1, 4))
    transforms = {}
    for key, *values in _rows(cif, "pdbx_struct_oper_list", fields):
        if key not in ids:
            continue
        transform = np.asarray(values, dtype=float)
        rotation = transform[:9].reshape(3, 3)
        if (
            not np.isfinite(transform).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6, rtol=0)
        ):
            raise ValueError("invalid rigid transform")
        if key in transforms or any(np.allclose(transform, other, atol=1e-6, rtol=0) for other in transforms.values()):
            raise ValueError("ambiguous or duplicate assembly operation")
        transforms[key] = transform
    if set(transforms) != set(ids):
        raise ValueError("missing assembly operation")
    return count, details, ids


def review(root: Path):
    from benchmarks.component_roles import _deposit, revised_plinder_reviews
    from benchmarks.plinder_review import load_records

    ledger = revised_plinder_reviews().set_index("system_id", verify_integrity=True)
    records = {r.system_id: r for r in load_records(root).itertuples()}
    blocked = ledger[ledger.blocking_reasons == "assembly_operations"]
    for entry, group in blocked.groupby("entry_pdb_id"):
        first = group.iloc[0]
        name = f"pdb_0000{entry}_xyz_v{first.major}-{first.minor}.cif.gz"
        cif = _deposit(root, "plinder", entry, name, first.major, first.minor, "")
        (protein,) = set(cif["_pdbx_poly_seq_scheme.asym_id"])
        codes = set(_rows(cif, "atom_site", ["label_asym_id", "label_comp_id"]))
        assemblies = {}
        for key, saved in ledger[ledger.entry_pdb_id == entry].iterrows():
            row = records[key]
            ligand = row.ligand_asym_id
            instance = str(row.ligand_instance)
            if (
                (row.source_mmcif_major_revision, row.source_mmcif_minor_revision) != (first.major, first.minor)
                or (saved.major, saved.minor) != (first.major, first.minor)
                or list(row.system_protein_chains_asym_id) != [f"{instance}.{protein}"]
                or key != f"{entry}__{row.system_biounit_id}__{instance}.{protein}__{instance}.{ligand}"
                or {code for label, code in codes if label == ligand} != {row.ligand_ccd_code}
            ):
                raise ValueError(f"assembly identity mismatch for {key}")
            assemblies[key] = assembly_info(cif, row.system_biounit_id, protein, ligand)
            if not 1 <= int(instance) <= assemblies[key][0]:
                raise ValueError("invalid copy index")
        for key in group.index:
            count, details, operations = assemblies[key]
            if count <= 1:
                raise ValueError("unexpected single-copy assembly in blocked queue")
            matches = [
                (other, origin)
                for other, (copies, origin, _) in assemblies.items()
                if copies == 1 and records[other].ligand_asym_id == records[key].ligand_asym_id
            ]
            if len(matches) != 1:
                raise ValueError("expected one separately reviewed monomer")
            monomer, origin = matches[0]
            yield dict(
                system_id=key,
                protein_copies=count,
                operation_ids="|".join(operations),
                assembly_source=details,
                disposition="outside_monomer_scope",
                monomer_id=monomer,
                monomer_source=origin,
                monomer_tier=ledger.at[monomer, "source_tier"],
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    rows = list(review(parser.parse_args().root))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
