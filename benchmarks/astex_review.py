"""Compare the pinned Astex processed files and PLINDER source evidence offline."""

import argparse
import sys
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from benchmarks.astex_queue import screen
from benchmarks.deposit_audit import compare_file
from benchmarks.plinder_review import assess
from benchmarks.reference_audit import audit_archive
from benchmarks.reference_tiers import review

COLLECTION = "astex_diverse_set"


def _csv_values(row):
    """Match the string/null conventions of the historical tier audit."""
    return {k: "" if v is None else str(v) for k, v in row.items()}


def combine(source, processed, deposit):
    """Preserve both assessments. Retain the more restrictive tier on disagreement."""
    historical = review(_csv_values(processed), _csv_values(deposit))
    if deposit["declared_positions"] != source["chain_length"] or deposit["ligand_atoms"] != source["ligand_atoms"]:
        raise ValueError("inconsistent reference counts")
    tiers = ("primary_review", "sensitivity_review", "unresolved")
    tier = max((source["source_tier"], historical["tier"]), key=tiers.index)
    return {
        "source_id": processed["source_id"],
        "system_id": source["system_id"],
        "tier": tier,
        "source_tier": source["source_tier"],
        "processed_tier": historical["tier"],
        "reader_pass": historical["reader_pass"],
        "first_rejection": processed["first_rejection"],
        **{
            key: "|".join(dict.fromkeys(filter(None, (source[key] + "|" + historical[key]).split("|"))))
            for key in ("blocking_reasons", "sensitivity_reasons", "review_notes")
        },
        **{k: v for k, v in deposit.items() if k != "source_id"},
    }


def audit(root):
    archive = root / "posebusters.zip"
    sources = root / "sources"
    roster = screen(sources)
    selected = roster[roster.reason_code == "matched"]
    annotations = pd.read_parquet(
        sources / "annotation_table.parquet",
        columns=[
            "system_id",
            "ligand_id",
            "ligand_asym_id",
            "system_biounit_id",
            "ligand_instance",
            "system_protein_chains_asym_id",
            "ligand_num_heavy_atoms",
            "ligand_ccd_code",
        ],
        filters=[("system_id", "in", selected.system_id.tolist())],
    )
    records = selected.merge(annotations, on=["system_id", "ligand_id"], how="left", validate="1:1")
    if records.isna().any().any() or not records.ccd.eq(records.ligand_ccd_code).all():
        raise ValueError("incomplete Astex identity metadata")
    controls = audit_archive(archive, records.source_id.tolist(), collection=COLLECTION)
    output = []
    with ZipFile(archive) as z:
        for row, control in zip(records.itertuples(), controls, strict=True):
            source = assess(row, root / "astex")
            prefix = f"{COLLECTION}/{row.source_id}/{row.source_id}"
            filename = f"pdb_0000{row.entry_pdb_id}_xyz_v{source['major']}-{source['minor']}.cif.gz"
            deposit = compare_file(
                root / "astex" / "plinder-deposits" / filename,
                row.source_id,
                z.read(prefix + "_protein.pdb"),
                z.read(prefix + "_ligand.sdf"),
            )
            output.append(combine(source, control, deposit))
    return pd.DataFrame(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    audit(parser.parse_args().root).to_csv(sys.stdout, index=False)
