"""Historical PLINDER control and revised offline source review routes."""

from __future__ import annotations

import argparse
import sys
import zipfile
from numbers import Integral
from pathlib import Path

import pandas as pd

_OUTPUT = [
    "entry_pdb_id",
    "system_id",
    "ligand_num_heavy_atoms",
    "chain_length",
    "source_mmcif_major_revision",
    "source_mmcif_minor_revision",
]


def _read(root: Path, filename: str, columns: list[str]) -> pd.DataFrame:
    path = root / filename
    if not path.is_file():
        raise ValueError(f"missing PLINDER metadata file: {filename}")
    frame = pd.read_parquet(path, columns=columns)
    if any(column not in frame.columns for column in columns):
        raise ValueError(f"{filename} is missing required columns")
    return frame


def _excluded_accessions(root: Path) -> set[str]:
    excluded: set[str] = set()
    archive = root.parent / "posebusters.zip"
    try:
        with zipfile.ZipFile(archive) as zipped:
            for filename in ("posebusters_benchmark_set_ids.txt", "astex_diverse_set_ids.txt"):
                for line in zipped.read(filename).decode("utf-8").splitlines():
                    identifier = line.strip()
                    if identifier:
                        excluded.add(identifier.split("_", 1)[0].lower())
    except (OSError, KeyError, UnicodeDecodeError, zipfile.BadZipFile) as exc:
        raise ValueError("could not read PoseBusters and Astex ID lists") from exc
    foldbench = root / "foldbench.csv"
    if not foldbench.is_file():
        raise ValueError("missing FoldBench accession file")
    try:
        frame = pd.read_csv(foldbench, usecols=["pdb_id"], keep_default_na=False)
    except (ValueError, OSError) as exc:
        raise ValueError("FoldBench file is missing pdb_id values") from exc
    for pdb_id in frame["pdb_id"]:
        identifier = str(pdb_id).strip().lower().split("-assembly", 1)[0]
        if not identifier:
            raise ValueError("FoldBench contains an empty PDB accession")
        excluded.add(identifier)
    return excluded


def load_queue(root: Path) -> pd.DataFrame:
    """Load matching PLINDER systems outside PoseBusters, Astex and FoldBench.

    The result preserves matching system rows, so an entry can appear more than
    once when distinct systems independently meet the source metadata criteria.
    """
    broad, qualifying, sources = metadata_filters(root)
    excluded = _excluded_accessions(Path(root))
    broad = broad[~broad["entry_pdb_id"].str.lower().isin(excluded)]
    selected = broad[["entry_pdb_id", "chain_length"]].merge(
        qualifying, on="entry_pdb_id", how="inner", validate="one_to_many"
    )
    return _with_revisions(selected, sources)[_OUTPUT]


def _with_revisions(selected, sources):
    selected = selected.merge(sources, on="entry_pdb_id", how="left", validate="many_to_one")
    if selected[["source_mmcif_major_revision", "source_mmcif_minor_revision"]].isna().any().any():
        raise ValueError("matching entries are missing source revision metadata")
    if selected["system_id"].duplicated().any():
        raise ValueError("matching annotation rows must have unique system_id values")
    return selected.sort_values(["entry_pdb_id", "system_id"], kind="stable").reset_index(drop=True)


def _inputs(root):
    root = Path(root)
    metadata = _read(
        root,
        "entry_metadata.parquet",
        [
            "entry_pdb_id",
            "entry_source_taxonomy_ids",
            "entry_oligomeric_state",
            "entry_determination_method",
            "entry_resolution",
        ],
    )
    chains = _read(root, "entry_chains.selected.parquet", ["entry_pdb_id", "chain_receptor_type", "chain_length"])
    annotations = _read(
        root,
        "annotation_table.review.parquet",
        [
            "entry_pdb_id",
            "system_id",
            "system_receptor_type",
            "system_num_protein_chains",
            "system_num_ligand_chains",
            "system_num_covalent_ligands",
            "system_pass_validation_criteria",
            "ligand_is_proper",
            "ligand_num_heavy_atoms",
        ],
    )
    sources = _read(
        root,
        "entry_sources.parquet",
        ["entry_pdb_id", "source_mmcif_major_revision", "source_mmcif_minor_revision"],
    )
    for name, frame in (("entry_metadata", metadata), ("entry_sources", sources)):
        if frame["entry_pdb_id"].isna().any() or frame["entry_pdb_id"].duplicated().any():
            raise ValueError(f"{name} must have unique nonempty entry_pdb_id values")
    if annotations["system_id"].isna().any():
        raise ValueError("annotation table contains empty system_id values")
    if chains["entry_pdb_id"].isna().any() or chains["chain_receptor_type"].isna().any():
        raise ValueError("selected chain rows need entry and receptor type values")

    return metadata, chains, annotations, sources


def _monomer_xray(metadata):
    return (
        metadata["entry_oligomeric_state"].eq("monomeric")
        & metadata["entry_determination_method"].str.upper().eq("X-RAY DIFFRACTION")
        & metadata["entry_resolution"].gt(0)
        & metadata["entry_resolution"].le(2.5)
    )


def _system_checks(annotations):
    return (
        annotations["system_receptor_type"].eq("protein")
        & annotations["system_num_protein_chains"].eq(1)
        & annotations["system_num_covalent_ligands"].eq(0)
        & annotations["system_pass_validation_criteria"].eq(True)
    )


def metadata_filters(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return broad single-protein entries, qualifying annotations and source revisions."""
    metadata, chains, annotations, sources = _inputs(root)
    one_protein_chains = chains[
        ~chains["entry_pdb_id"].duplicated(keep=False) & chains["chain_receptor_type"].eq("protein")
    ]

    broad = metadata[
        metadata["entry_source_taxonomy_ids"].map(lambda ids: len(ids) > 0 and set(ids) == {9606})
        & _monomer_xray(metadata)
    ]
    broad = broad.merge(
        one_protein_chains[["entry_pdb_id", "chain_length"]],
        on="entry_pdb_id",
        how="inner",
        validate="one_to_one",
    )

    qualifying = annotations[
        _system_checks(annotations)
        & annotations["system_num_ligand_chains"].eq(1)
        & annotations["ligand_is_proper"].eq(True)
    ]
    return broad, qualifying, sources


def _taxonomy(ids):
    if ids is None or not hasattr(ids, "__iter__"):
        return "mixed_or_missing"
    values = set(ids)
    if len(values) != 1:
        return "mixed_or_missing"
    taxon = next(iter(values))
    if isinstance(taxon, bool) or not isinstance(taxon, Integral) or taxon <= 0:
        return "mixed_or_missing"
    return "human" if taxon == 9606 else "other_single"


def review_routes(root: Path) -> pd.DataFrame:
    """Screen for further review only. Never infer assembly membership or discard an extra ligand."""
    metadata, chains, annotations, sources = _inputs(root)
    key = "entry_pdb_id"
    entries = metadata.loc[
        _monomer_xray(metadata) & ~metadata[key].str.lower().isin(_excluded_accessions(root)),
        [key, "entry_source_taxonomy_ids"],
    ].copy()
    entries["taxonomy"] = entries.pop("entry_source_taxonomy_ids").map(_taxonomy)
    # A deposit may contain several crystal copies. Never take the first copy's
    # length as evidence for the chain selected by an assembly operation.
    proteins = chains[~chains[key].isin(chains.loc[chains.chain_receptor_type.ne("protein"), key])]
    counts = proteins.groupby(key).agg(copies=(key, "size"), chain_length=("chain_length", "first"))
    counts["assembly_review"] = counts.pop("copies").gt(1)
    counts["chain_length"] = counts.chain_length.astype("Int64").mask(counts.assembly_review)
    entries = entries.merge(counts, on=key, validate="1:1")

    subset = annotations[annotations[key].isin(entries[key])].copy()
    subset["valid"] = (
        _system_checks(subset).fillna(False) & subset.system_num_ligand_chains.notna() & subset.ligand_is_proper.notna()
    )
    by_system = subset.groupby("system_id")
    # Require complete, consistent annotation rows before even flagging
    # additional ligand chains for review. Several proper ligands stay out.
    complete = (
        by_system.valid.transform("all")
        & by_system.entry_pdb_id.transform("nunique").eq(1)
        & by_system.system_num_ligand_chains.transform("nunique").eq(1)
        & by_system.system_id.transform("size").eq(subset.system_num_ligand_chains)
        & by_system.ligand_is_proper.transform("sum").eq(1)
    )
    atoms = subset.ligand_num_heavy_atoms
    proper = subset.ligand_is_proper.eq(True) & atoms.gt(0) & atoms.mod(1).eq(0)
    selected = subset[complete & proper].merge(entries, on=key, validate="m:1")
    selected["component_review"] = selected.system_num_ligand_chains.gt(1)
    manual = selected.assembly_review | selected.component_review | selected.taxonomy.eq("mixed_or_missing")
    selected["route"] = "source_review"
    selected.loc[manual, "route"] = "manual_review"
    cols = [*_OUTPUT, "taxonomy", "assembly_review", "component_review", "route"]
    return _with_revisions(selected, sources)[cols]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("--systems", action="store_true", help="Print individual review routes instead of counts")
    args = parser.parse_args()
    rows = review_routes(args.sources)
    if not args.systems:
        rows = rows.groupby(["route", "taxonomy", "assembly_review", "component_review"], as_index=False).agg(
            systems=("system_id", "size"), accessions=("entry_pdb_id", "nunique")
        )
    rows.to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
