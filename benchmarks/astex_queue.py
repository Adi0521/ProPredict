"""Offline exact-identity screen for the Astex Diverse Set roster."""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

from benchmarks.plinder_queue import metadata_filters

_OUTPUT = [
    "source_id",
    "entry_pdb_id",
    "ccd",
    "chain_length",
    "source_mmcif_major_revision",
    "source_mmcif_minor_revision",
    "system_id",
    "ligand_id",
    "chain",
    "reason_code",
]
_IDENTITY = ["entry_pdb_id", "system_id", "ligand_ccd_code", "ligand_id", "system_protein_chains_asym_id"]


def _excluded_accessions(root: Path) -> tuple[set[str], set[str]]:
    try:
        with zipfile.ZipFile(root.parent / "posebusters.zip") as archive:
            lines = archive.read("posebusters_benchmark_set_ids.txt").decode("utf-8").splitlines()
    except (OSError, KeyError, UnicodeDecodeError, zipfile.BadZipFile) as exc:
        raise ValueError("could not read PoseBusters ID list") from exc
    archive_ids = {line.strip().split("_", 1)[0].lower() for line in lines if line.strip()}
    path = root / "foldbench.csv"
    if not path.is_file():
        raise ValueError("missing FoldBench accession file")
    try:
        frame = pd.read_csv(path, usecols=["pdb_id"], keep_default_na=False)
    except (ValueError, OSError) as exc:
        raise ValueError("FoldBench file is missing pdb_id values") from exc
    foldbench_ids = {str(value).strip().lower().split("-assembly", 1)[0] for value in frame["pdb_id"]}
    if "" in foldbench_ids:
        raise ValueError("FoldBench contains an empty PDB accession")
    return archive_ids, foldbench_ids


def screen(root: Path) -> pd.DataFrame:
    """Classify the 85 Astex roster entries against local PLINDER metadata."""
    root = Path(root)
    try:
        with zipfile.ZipFile(root.parent / "posebusters.zip") as archive:
            lines = archive.read("astex_diverse_set_ids.txt").decode("utf-8").splitlines()
    except (OSError, KeyError, UnicodeDecodeError, zipfile.BadZipFile) as exc:
        raise ValueError("could not read Astex ID list") from exc
    source_ids = [line.strip() for line in lines if line.strip()]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("Astex roster contains duplicate source IDs")
    parsed = []
    for source_id in source_ids:
        parts = source_id.split("_", 1)
        if not re.fullmatch(r"[A-Za-z0-9]{4}_[A-Za-z0-9]+", source_id):
            raise ValueError(f"invalid Astex source ID: {source_id}")
        parsed.append((parts[0].lower(), parts[1].upper()))

    broad, qualifying, sources = metadata_filters(root)
    annotations_path = root / "annotation_table.parquet"
    if not annotations_path.is_file():
        raise ValueError("missing PLINDER annotation_table.parquet")
    accessions = sorted({entry for entry, _ in parsed})
    annotations = pd.read_parquet(annotations_path, columns=_IDENTITY, filters=[("entry_pdb_id", "in", accessions)])
    if annotations[_IDENTITY].isna().any().any():
        raise ValueError("annotation table contains incomplete exact identity metadata")
    annotations["_entry"] = annotations.entry_pdb_id.astype(str).str.lower()
    annotations["_ccd"] = annotations.ligand_ccd_code.astype(str).str.upper()
    broad_ids = set(broad.entry_pdb_id.astype(str).str.lower())
    qualifying_ids = set(qualifying.system_id.astype(str))
    source_map = sources.set_index(sources.entry_pdb_id.astype(str).str.lower())
    broad_map = {str(row.entry_pdb_id).lower(): row.chain_length for row in broad.itertuples()}
    archive_ids, foldbench_ids = _excluded_accessions(root)

    results = []
    for source_id, (entry, ccd) in zip(source_ids, parsed, strict=True):
        record = dict.fromkeys(_OUTPUT, pd.NA)
        record.update(source_id=source_id, entry_pdb_id=entry, ccd=ccd)
        if entry in archive_ids:
            reason = "archive_overlap"
        elif entry in foldbench_ids:
            reason = "foldbench_overlap"
        elif entry not in broad_ids:
            reason = "outside_broad_screen"
        else:
            record["chain_length"] = broad_map[entry]
            if entry not in source_map.index:
                raise ValueError(f"missing source metadata for {entry}")
            rev = source_map.loc[entry]
            if pd.isna(rev.source_mmcif_major_revision) or pd.isna(rev.source_mmcif_minor_revision):
                raise ValueError(f"broad Astex entry {entry} is missing source revision metadata")
            record["source_mmcif_major_revision"] = rev.source_mmcif_major_revision
            record["source_mmcif_minor_revision"] = rev.source_mmcif_minor_revision
            matches = annotations[annotations._entry.eq(entry) & annotations._ccd.eq(ccd)]
            if matches.empty:
                reason = "missing_identity"
            elif len(matches) != 1:
                reason = "ambiguous_identity"
            else:
                candidate = matches.iloc[0]
                chains = candidate.system_protein_chains_asym_id
                if not pd.api.types.is_list_like(chains):
                    reason = "ambiguous_identity"
                elif len(chains) != 1 or not re.fullmatch(r"[1-9][0-9]*\.[A-Za-z0-9]+", str(chains[0])):
                    reason = "ambiguous_identity"
                else:
                    record.update(
                        system_id=candidate.system_id,
                        ligand_id=candidate.ligand_id,
                        chain=str(chains[0]).split(".", 1)[1],
                    )
                    reason = "matched" if str(candidate.system_id) in qualifying_ids else "not_qualifying"
        record["reason_code"] = reason
        results.append(record)
    return pd.DataFrame(results, columns=_OUTPUT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Local PLINDER sources directory")
    args = parser.parse_args()
    screen(args.root).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
