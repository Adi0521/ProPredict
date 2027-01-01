"""Reconcile missing terminal positions with the pinned construct and alignment annotations."""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

from benchmarks.reference_positions import position_map


def _rows(cif, category, fields):
    return zip(*(cif.get(f"_{category}.{k}", ()) for k in fields.split()), strict=True)


def _unique_sequence(rows):
    sequence = {}
    for index, residue in rows:
        number = int(index)
        if number in sequence or residue in {"", ".", "?"}:
            raise ValueError("ambiguous sequence position")
        sequence[number] = residue
    if not sequence or set(sequence) != set(range(1, len(sequence) + 1)):
        raise ValueError("incomplete sequence")
    return sequence


def terminal_evidence(cif, positions):
    """Explain missing ends only. No sequence is truncated or reconstructed."""
    (entity,) = set(cif["_pdbx_poly_seq_scheme.entity_id"])
    (label,) = set(cif["_pdbx_poly_seq_scheme.asym_id"])
    (author,) = set(cif["_pdbx_poly_seq_scheme.pdb_strand_id"])
    scheme = _unique_sequence(_rows(cif, "pdbx_poly_seq_scheme", "seq_id mon_id"))
    declared = _unique_sequence(
        (i, residue) for key, i, residue in _rows(cif, "entity_poly_seq", "entity_id num mon_id") if key == entity
    )
    if declared != scheme or not positions:
        raise ValueError("polymer declaration mismatch")
    first, last = positions[0][0], positions[-1][0]
    if [p[0] for p in positions] != list(range(first, last + 1)) or any(
        p[1] != author or declared.get(p[0]) != p[-1] for p in positions
    ):
        raise ValueError("observed polymer does not match the declared span")
    missing = set(range(1, first)) | set(range(last + 1, len(declared) + 1))
    if not missing:
        raise ValueError("expected missing terminal positions")
    absent = {}
    fields = "PDB_model_num polymer_flag label_asym_id label_seq_id label_comp_id"
    for model, polymer, chain, index, residue in _rows(cif, "pdbx_unobs_or_zero_occ_residues", fields):
        if (model, polymer, chain) != ("1", "Y", label):
            continue
        number = int(index)
        if number in absent or number not in missing or declared[number] != residue:
            raise ValueError("conflicting unobserved residue")
        absent[number] = residue

    alignments = set()
    aligned = set()
    fields = "align_id pdbx_strand_id seq_align_beg seq_align_end"
    for key, chain, start, end in _rows(cif, "struct_ref_seq", fields):
        if chain != author:
            continue
        if key in {"", "?", "."} or key in alignments or not 1 <= int(start) <= int(end) <= len(declared):
            raise ValueError("ambiguous reference alignment")
        alignments.add(key)
        aligned.update(range(int(start), int(end) + 1))

    # A missing terminal position inside any alignment takes precedence over a tag annotation.
    annotations = defaultdict(list)
    initiators = set()
    fields = "align_id pdbx_pdb_strand_id seq_num mon_id details db_mon_id"
    for key, chain, index, residue, details, db_residue in _rows(cif, "struct_ref_seq_dif", fields):
        if chain != author or index in {"?", "."}:
            continue
        number = int(index)
        if number in missing:
            if (
                number == 1
                and key in alignments
                and residue == declared[number] == "MET"
                and details.strip().casefold() == "initiating methionine"
            ):
                initiators.add(number)
            annotations[number].append(
                key in alignments
                and residue == declared[number]
                and details.strip().casefold() in {"expression tag", "cloning artifact"}
                and db_residue in {"?", "."}
            )
    tagged = {i for i in missing - aligned if i in absent and annotations[i] == [True]}
    aligned &= missing
    unclassified = missing - aligned - tagged
    route = "tag_only_review" if tagged == missing else "unclassified_hold"
    if aligned:
        route = "aligned_terminus_hold"
    return {
        "n_missing": first - 1,
        "c_missing": len(declared) - last,
        "tagged": len(tagged),
        "aligned": len(aligned),
        "unclassified": len(unclassified),
        "unclassified_initiator": len(initiators & unclassified),
        "unobserved_confirmed": len(absent),
        "route": route,
    }


def review(root: Path):
    from benchmarks.component_roles import _deposit, _primary
    from benchmarks.reference_tiers import AUDIT_DIR

    with (AUDIT_DIR / "pocket-component-roles.csv").open(newline="") as stream:
        roles = {r["record_id"]: r["review_route"] for r in csv.DictReader(stream)}
    for source, key, name, major, minor, digest, notes in _primary():
        if "terminal_missing" not in notes.split("|"):
            continue
        cif = _deposit(root, source, key[:4].lower(), name, major, minor, digest)
        positions = position_map(cif)
        yield {
            "source": source,
            "record_id": key,
            "observed": len(positions),
            **terminal_evidence(cif, positions),
            "component_route": roles[key],
            "review_notes": notes,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    rows = list(review(parser.parse_args().root))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
