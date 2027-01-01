"""Verify deposited polymer positions without rewriting author residue identifiers."""

import argparse
import csv
import re
import sys
from pathlib import Path

from benchmarks.deposit_coverage import coverage

Position = tuple[int, str, int, str, str]


def _identity(chain, number, insertion, name):
    if chain in {"", ".", "?"} or name in {"", ".", "?"} or not re.fullmatch(r"-?\d+", number):
        raise ValueError("missing polymer identity")
    if insertion in {".", "?"}:
        insertion = ""
    elif len(insertion) != 1 or not insertion.isalnum():
        raise ValueError("ambiguous insertion code")
    return chain, int(number), insertion, name


def position_map(cif: dict) -> tuple[Position, ...]:
    """Require a one-to-one ordered author map over a contiguous observed span."""
    counts = coverage(cif)
    if counts["internal_missing"] or counts["zero_only"]:
        raise ValueError("internal missing or zero-only position")
    models = cif["_atom_site.pdbx_PDB_model_num"]
    if len(models) != len(cif["_atom_site.label_asym_id"]) or set(models) != {"1"}:
        raise ValueError("expected a single deposited model")
    chain = cif["_pdbx_poly_seq_scheme.asym_id"][0]
    scheme = "seq_id pdb_strand_id pdb_seq_num pdb_ins_code mon_id"
    declared = {
        int(index): identity
        for index, *identity in zip(*(cif["_pdbx_poly_seq_scheme." + k] for k in scheme.split()), strict=True)
    }
    sites = "label_asym_id label_seq_id type_symbol auth_asym_id auth_seq_id pdbx_PDB_ins_code label_comp_id"
    observed = {}
    seen = set()
    previous = None
    for label, index, element, *fields in zip(*(cif["_atom_site." + k] for k in sites.split()), strict=True):
        if label != chain or element.upper() in {"H", "D"}:
            continue
        index = int(index)
        identity = _identity(*fields)
        if index != previous:
            if previous is not None and index != previous + 1:
                raise ValueError("observed position order mismatch")
            if identity[:3] in seen or identity != _identity(*declared[index]):
                raise ValueError("duplicate or mismatched author identity")
            observed[index] = identity
            seen.add(identity[:3])
            previous = index
        elif observed[index] != identity:
            raise ValueError("inconsistent atom identities within a residue")
    if not observed or len({item[0] for item in observed.values()}) != 1:
        raise ValueError("expected one observed author chain")
    return tuple((index, *identity) for index, identity in observed.items())


def check_order(residues, positions: tuple[Position, ...]):
    """Verify every processed residue in its original order, including insertion codes."""
    actual = [(r.parent.id, r.id[1], r.id[2].strip(), r.resname) for r in residues]
    if actual != [p[1:] for p in positions]:
        raise ValueError("processed residues differ from deposited position map")


def review(root: Path):
    from benchmarks.component_roles import _deposit, _primary
    from benchmarks.pocket_receptor import _protein_residues
    from benchmarks.reference_audit import iter_references

    for source, key, name, major, minor, digest, notes in _primary():
        if not {"numbering_gap", "insertion_code"}.intersection(notes.split("|")):
            continue
        cif = _deposit(root, source, key[:4].lower(), name, major, minor, digest)
        positions = position_map(cif)
        processed = "unavailable"
        if source == "astex":
            from benchmarks.reference_tiers import AUDIT_DIR

            with (AUDIT_DIR / "astex-review.csv").open(newline="") as stream:
                (code,) = [r["source_id"] for r in csv.DictReader(stream) if r["system_id"] == key]
            ((_, _, _, model, chain, _),) = iter_references(
                root / "posebusters.zip", [code], collection="astex_diverse_set"
            )
            check_order(_protein_residues(model[chain]), positions)
            processed = "matched"
        yield {
            "source": source,
            "system_id": key,
            "observed": len(positions),
            "first_label": positions[0][0],
            "last_label": positions[-1][0],
            "terminal_missing": len(cif["_pdbx_poly_seq_scheme.seq_id"]) - len(positions),
            "insertions": sum(bool(p[3]) for p in positions),
            "numbering_breaks": sum(b[2] != a[2] + 1 for a, b in zip(positions, positions[1:], strict=False)),
            "processed_order": processed,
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
