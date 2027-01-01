"""Offline accession and exact-identity screen for FoldBench interfaces."""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

from benchmarks.plinder_queue import metadata_filters

_IDENTITY_COLUMNS = [
    "system_id",
    "ligand_asym_id",
    "ligand_ccd_code",
    "system_protein_chains_asym_id",
    "system_biounit_id",
    "ligand_instance",
]
_EVIDENCE_COLUMNS = [
    "system_id",
    "ligand_ccd_code",
    "chain_length",
    "source_mmcif_major_revision",
    "source_mmcif_minor_revision",
]


def _archive_accessions(root: Path) -> set[str]:
    try:
        with zipfile.ZipFile(root.parent / "posebusters.zip") as archive:
            lines = archive.read("posebusters_benchmark_set_ids.txt").decode("utf-8").splitlines()
    except (OSError, KeyError, UnicodeDecodeError, zipfile.BadZipFile) as exc:
        raise ValueError("could not read PoseBusters ID list") from exc
    return {line.strip().lower().split("_", 1)[0] for line in lines if line.strip()}


def _native_chain(value: str) -> str:
    match = re.fullmatch(r"(.+?)(?:-(\d+))?", str(value).strip())
    if match is None:
        return ""
    asym, instance = match.groups()
    return f"{instance or '1'}.{asym}"


def read_interfaces(root: Path) -> pd.DataFrame:
    """Read and validate the named interface roster without applying a screen."""
    root = Path(root)
    foldbench_path = root / "foldbench.csv"
    if not foldbench_path.is_file():
        raise ValueError("missing FoldBench accession file")
    foldbench = pd.read_csv(foldbench_path, keep_default_na=False)
    required = {
        "pdb_id",
        "native_chain_id_1",
        "native_chain_id_2",
        "native_chain_type_1",
        "native_chain_type_2",
        "ligand_id",
    }
    if not required.issubset(foldbench.columns):
        raise ValueError("FoldBench file is missing interface identity columns")
    if (
        not foldbench.native_chain_type_1.eq("protein").all()
        or not foldbench.native_chain_type_2.eq("ligand").all()
        or not foldbench.pdb_id.str.fullmatch(r"[a-z0-9]{4}-assembly[1-9][0-9]*").all()
        or not foldbench.ligand_id.str.fullmatch(r"\([a-zA-Z0-9]+\)").all()
        or foldbench.duplicated(subset=sorted(required)).any()
    ):
        raise ValueError("invalid or duplicated FoldBench interface")
    foldbench["entry_pdb_id"] = foldbench.pdb_id.str[:4]
    foldbench["pdb_assembly_id"] = foldbench.pdb_id.str.split("-assembly").str[-1]
    foldbench["native_protein_chain_asym_id"] = foldbench["native_chain_id_1"].map(_native_chain)
    foldbench["native_ligand_chain_asym_id"] = foldbench["native_chain_id_2"].map(_native_chain)
    foldbench["foldbench_ligand_ccd_code"] = foldbench.ligand_id.str[1:-1].str.upper()

    return foldbench


def screen(root: Path) -> pd.DataFrame:
    """Classify every FoldBench interface against the local PLINDER snapshot."""
    root = Path(root)
    foldbench = read_interfaces(root)
    broad, qualifying, sources = metadata_filters(root)
    foldbench_accessions = set(foldbench["entry_pdb_id"])
    broad = broad[broad["entry_pdb_id"].str.lower().isin(foldbench_accessions)]
    broad_ids = set(broad["entry_pdb_id"].str.lower())
    qualifying = qualifying[qualifying["entry_pdb_id"].str.lower().isin(broad_ids)]
    qualifying = qualifying.merge(broad[["entry_pdb_id", "chain_length"]], on="entry_pdb_id", validate="many_to_one")
    qualifying = qualifying.merge(sources, on="entry_pdb_id", how="left", validate="many_to_one")
    revision_columns = ["source_mmcif_major_revision", "source_mmcif_minor_revision"]
    if qualifying[revision_columns].isna().any().any():
        raise ValueError("qualifying FoldBench entries are missing source revision metadata")
    identities_path = root / "annotation_identity.parquet"
    if not identities_path.is_file():
        raise ValueError("missing PLINDER annotation_identity.parquet")
    identities = pd.read_parquet(identities_path, columns=_IDENTITY_COLUMNS)
    identities = identities[identities.system_id.isin(qualifying.system_id)]
    candidates = qualifying.merge(identities, on="system_id", how="left", validate="one_to_one")
    if candidates[_IDENTITY_COLUMNS].isna().any().any():
        raise ValueError("qualifying FoldBench systems are missing annotation identity metadata")
    candidates["entry_pdb_id"] = candidates["entry_pdb_id"].str.lower()
    candidates["_protein_chain"] = candidates["system_protein_chains_asym_id"].map(
        lambda chains: str(chains[0]) if len(chains) == 1 else ""
    )
    candidates["_ligand_chain"] = candidates.ligand_instance.astype(str) + "." + candidates.ligand_asym_id
    candidates["_assembly"] = candidates["system_biounit_id"].astype(str)
    candidates["_ccd"] = candidates["ligand_ccd_code"].astype(str).str.upper()
    by_accession = {key: group for key, group in candidates.groupby("entry_pdb_id", sort=False)}
    archive_ids = _archive_accessions(root)

    results = []
    for row in foldbench.to_dict("records"):
        record = dict.fromkeys(_EVIDENCE_COLUMNS, pd.NA)
        accession = row["entry_pdb_id"]
        options = by_accession.get(accession, candidates.iloc[0:0])
        if accession in archive_ids:
            reason = "archive_overlap"
        elif accession not in broad_ids:
            reason = "outside_broad_screen"
        elif options.empty:
            reason = "no_qualifying_system_at_accession"
        else:
            code = options[options["_ccd"].eq(row["foldbench_ligand_ccd_code"])]
            if code.empty:
                reason = "ligand_code_mismatch"
                if len(options) == 1:
                    record.update(options.iloc[0][_EVIDENCE_COLUMNS].to_dict())
            else:
                exact = code[
                    code["_protein_chain"].eq(row["native_protein_chain_asym_id"])
                    & code["_ligand_chain"].eq(row["native_ligand_chain_asym_id"])
                    & code["_assembly"].eq(row["pdb_assembly_id"])
                ]
                if len(exact) == 1:
                    reason = "matched"
                    record.update(exact.iloc[0][_EVIDENCE_COLUMNS].to_dict())
                elif len(exact) > 1:
                    reason = "ambiguous"
                else:
                    reason = "chain_or_assembly_mismatch"
                    if len(code) == 1:
                        record.update(code.iloc[0][_EVIDENCE_COLUMNS].to_dict())
        results.append({**row, **record, "reason_code": reason})
    return pd.DataFrame(results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Local PLINDER sources directory")
    args = parser.parse_args()
    screen(args.root).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
