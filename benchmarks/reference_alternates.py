"""Localize all protein alternate sites in the pinned alternate-only sensitivity queue."""

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.pocket_geometry import reference_pocket_mask
from benchmarks.pocket_receptor import _BACKBONE


def inspect_alternates(cif, protein, ligand_xyz):
    """Use every observed heavy position, including other atoms in the same residue."""
    fields = "label_asym_id label_seq_id label_atom_id type_symbol label_alt_id occupancy Cartn_x Cartn_y Cartn_z"
    residues = defaultdict(list)
    sites = defaultdict(dict)
    for label, index, atom, element, alt, occ, x, y, z in zip(
        *(cif["_atom_site." + k] for k in fields.split()), strict=True
    ):
        if label != protein or element.upper() in {"H", "D"}:
            continue
        key = (int(index), atom)
        alt = "" if alt in {".", "?"} else alt
        xyz = (float(x), float(y), float(z))
        occ = float(occ)
        if not all(map(math.isfinite, xyz)) or not 0 <= occ <= 1 or alt in sites[key]:
            raise ValueError("invalid or duplicate protein atom position")
        sites[key][alt] = occ
        residues[key[0]].append(xyz)

    mask = reference_pocket_mask(tuple(np.asarray(coords) for coords in residues.values()), ligand_xyz)
    near = dict(zip(residues, mask.tolist(), strict=True))
    counts = dict.fromkeys(
        (
            "alternate_sites",
            "alternate_positions",
            "pocket_sites",
            "backbone_sites",
            "incomplete_sites",
            "partial_without_alt",
        ),
        0,
    )
    patterns = defaultdict(set)
    for (index, atom), alternatives in sites.items():
        if set(alternatives) == {""}:
            counts["partial_without_alt"] += alternatives[""] != 1.0
            continue
        counts["alternate_sites"] += 1
        counts["alternate_positions"] += len(alternatives) - int("" in alternatives)
        counts["pocket_sites"] += near[index]
        counts["backbone_sites"] += atom in _BACKBONE
        patterns[index].add(tuple(sorted(alternatives.items())))
        occupancies = alternatives.values()
        if (
            len(alternatives) < 2
            or "" in alternatives
            or min(occupancies) == 0
            or abs(math.fsum(occupancies) - 1.0) >= 0.0001
        ):
            counts["incomplete_sites"] += 1
    if not counts["alternate_sites"]:
        raise ValueError("missing protein alternates")
    counts["inconsistent_residues"] = sum(len(values) > 1 for values in patterns.values())
    held = any(
        counts[k]
        for k in ("pocket_sites", "backbone_sites", "incomplete_sites", "partial_without_alt", "inconsistent_residues")
    )
    return {**counts, "route": "retain_sensitivity" if held else "distant_sidechain_review"}


def review(root: Path):
    from benchmarks.component_roles import _deposit, revised_plinder_reviews
    from benchmarks.plinder_review import _evidence, load_records, source_reasons
    from benchmarks.reference_positions import position_map

    ledger = revised_plinder_reviews()
    queue = ledger[(ledger.source_tier == "sensitivity_review") & (ledger.sensitivity_reasons == "alternate_location")]
    records = {r.system_id: r for r in load_records(root).itertuples()}
    for r in queue.itertuples():
        row = records[r.system_id]
        if (r.entry_pdb_id, r.major, r.minor) != (
            row.entry_pdb_id,
            row.source_mmcif_major_revision,
            row.source_mmcif_minor_revision,
        ):
            raise ValueError("changed source revision")
        name = f"pdb_0000{r.entry_pdb_id}_xyz_v{r.major}-{r.minor}.cif.gz"
        cif = _deposit(root, "plinder", r.entry_pdb_id, name, r.major, r.minor, "")
        position_map(cif)
        sdf = root / "plinder-sdf" / f"{r.entry_pdb_id}_{row.ligand_asym_id}.sdf"
        flags, counts, xyz = _evidence(cif, row, sdf.read_bytes())
        blocked, uncertain, notes = source_reasons(flags, counts)
        if blocked or uncertain != ["alternate_location"] or "|".join(notes) != r.review_notes:
            raise ValueError(f"changed reference evidence for {r.system_id}")
        result = inspect_alternates(cif, cif["_pdbx_poly_seq_scheme.asym_id"][0], xyz)
        yield {"system_id": r.system_id, **result, "review_notes": r.review_notes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    rows = list(review(parser.parse_args().root))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
