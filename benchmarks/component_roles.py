"""Flag component evidence for primary reviews without approving any omission."""

import argparse
import gzip
import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

from benchmarks.plinder_review import _assembly, _read_source
from benchmarks.pocket_receptor import _WATER_NAMES
from benchmarks.reference_tiers import AUDIT_DIR


def companion_evidence(cif, members, protein, ligand):
    """Inventory non-water labels and reported connections in either direction."""
    codes = defaultdict(set)
    for label, code in zip(cif["_atom_site.label_asym_id"], cif["_atom_site.label_comp_id"], strict=True):
        if label in members and label not in (protein, ligand) and code not in _WATER_NAMES:
            codes[label].add(code)
    if any(len(names) != 1 for names in codes.values()):
        raise ValueError("ambiguous companion component")
    links = defaultdict(set)
    fields = ["conn_type_id", "ptnr1_label_asym_id", "ptnr2_label_asym_id"]
    for kind, left, right in zip(*(cif.get("_struct_conn." + k, ()) for k in fields), strict=True):
        links[left].add(kind)
        links[right].add(kind)
    return {label: (next(iter(names)), tuple(sorted(links[label]))) for label, names in sorted(codes.items())}


def _read(name):
    return pd.read_csv(AUDIT_DIR / name, keep_default_na=False)


def revised_plinder_reviews():
    """Apply the pinned revision replacements to the frozen source review."""
    old = _read("plinder-review.csv").set_index("system_id", verify_integrity=True)
    revised = _read("plinder-pinned-revisions.csv").set_index("system_id", verify_integrity=True)
    if not revised.index.equals(old.index[old.blocking_reasons == "different_major_revision"]):
        raise ValueError("revision replay mismatch")
    old.loc[revised.index] = revised
    return old.reset_index()


def _primary():
    for source, frame in (("plinder", revised_plinder_reviews()), ("foldbench", _read("foldbench-review.csv"))):
        for r in frame[frame.source_tier == "primary_review"].itertuples():
            name = f"pdb_0000{r.entry_pdb_id}_xyz_v{r.major}-{r.minor}.cif.gz"
            yield source, r.system_id, name, r.major, r.minor, "", r.review_notes

    astex = _read("astex-review.csv")
    for r in astex[astex.tier == "primary_review"].itertuples():
        yield "astex", r.system_id, r.file, r.major, None, r.sha256, r.review_notes

    historical = _read("pocket-review-tiers.csv")
    deposits = _read("pocket-deposits.csv")
    original = deposits[deposits.major == 1].set_index("source_id", verify_integrity=True)
    for r in historical[historical.tier == "primary_review"].itertuples():
        d = original.loc[r.source_id]
        yield "historical", r.source_id, d.file, d.major, None, d.sha256, r.review_notes


def _deposit(root, source, entry, name, major, minor, digest):
    folder = {"historical": "deposits", "plinder": "plinder-deposits"}.get(source, f"{source}/plinder-deposits")
    path = root / folder / name
    if digest and hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest() != digest:
        raise ValueError(f"unexpected deposit digest for {entry}")
    cif = _read_source(path)
    if (
        cif["_entry.id"] != [entry.upper()]
        or int(cif["_pdbx_audit_revision_history.major_revision"][-1]) != major
        or (minor is not None and int(cif["_pdbx_audit_revision_history.minor_revision"][-1]) != minor)
    ):
        raise ValueError(f"unexpected deposit revision for {entry}")
    return cif


def _growth_mentions(cif, code):
    """A literal name match is a lead for review. It cannot establish a component's role."""
    details = " ".join(cif.get("_exptl_crystal_grow.pdbx_details", [])).casefold()
    names = cif.get("_pdbx_entity_nonpoly.name", [])
    ids = cif.get("_pdbx_entity_nonpoly.comp_id", [])
    return any(
        k == code
        and name not in {"", ".", "?"}
        and re.search(r"(?<!\w)" + re.escape(name.casefold()) + r"(?!\w)", details)
        for k, name in zip(ids, names, strict=True)
    )


def role_route(target_cofactor: bool, evidence: list[set[str]]) -> str:
    """Report the first review needed while preserving all underlying flags."""
    if target_cofactor or any(flags - {"growth_name", "other_target"} for flags in evidence):
        return "component_scope_review"
    if any("other_target" in flags for flags in evidence):
        return "other_ligand_review"
    if any(not flags for flags in evidence):
        return "unknown_role"
    return "additive_review" if evidence else "standard_review"


def read_annotations(root: Path, entries):
    return pd.read_parquet(
        root / "sources" / "annotation_table.parquet",
        columns=[
            "system_id",
            "entry_pdb_id",
            "system_biounit_id",
            "ligand_asym_id",
            "ligand_instance",
            "ligand_ccd_code",
            "ligand_is_proper",
            "ligand_is_cofactor",
        ],
        filters=[("entry_pdb_id", "in", entries)],
    )


def component_record(source, key, notes, cif, annotations):
    entry = key[:4].lower()
    rows = annotations[annotations.entry_pdb_id == entry]
    historical = source == "historical"
    target = rows[rows.ligand_ccd_code == key[5:]] if historical else rows[rows.system_id == key]
    if len(target) != 1 or target.ligand_is_cofactor.isna().any():
        raise ValueError(f"ambiguous target annotation for {key}")
    t = target.iloc[0]
    (protein,) = set(cif["_pdbx_poly_seq_scheme.asym_id"])
    ligand = t.ligand_asym_id
    members = _assembly(cif, t.system_biounit_id, protein, ligand)
    pairs = zip(cif["_atom_site.label_asym_id"], cif["_atom_site.label_comp_id"], strict=True)
    if {code for label, code in pairs if label == ligand} != {t.ligand_ccd_code}:
        raise ValueError(f"target mismatch for {key}")
    extras = companion_evidence(cif, members, protein, ligand)
    if bool(extras) != ("extra_hetero" in notes.split("|")):
        raise ValueError(f"component inventory changed for {key}")
    companions = rows[
        (rows.system_biounit_id == t.system_biounit_id)
        & (rows.ligand_instance == t.ligand_instance)
        & rows.ligand_is_proper.eq(True)
    ]
    other_targets = set(zip(companions.ligand_asym_id, companions.ligand_ccd_code, strict=True))
    evidence = []
    roles = []
    for label, (code, links) in extras.items():
        flags = [*links]
        if (label, code) in other_targets:
            flags.append("other_target")
        if _growth_mentions(cif, code):
            flags.append("growth_name")
        roles.append(set(flags))
        evidence.append(f"{label}:{code}:{'+'.join(flags) or 'unknown'}")
    return dict(
        source=source,
        record_id=key,
        target_ccd=t.ligand_ccd_code,
        target_cofactor=bool(t.ligand_is_cofactor),
        companions="|".join(evidence),
        review_route=role_route(bool(t.ligand_is_cofactor), roles),
    )


def review(root: Path):
    records = list(_primary())
    entries = sorted({key[:4].lower() for _, key, *_ in records})
    annotations = read_annotations(root, entries)
    output = []
    for source, key, name, major, minor, digest, notes in records:
        cif = _deposit(root, source, key[:4].lower(), name, major, minor, digest)
        output.append(component_record(source, key, notes, cif, annotations))
    frame = pd.DataFrame(output)
    if frame.record_id.duplicated().any():
        raise ValueError("duplicate primary review")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    review(parser.parse_args().root).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
