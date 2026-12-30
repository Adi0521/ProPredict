"""Offline PLINDER metadata filter for the historical source review queue."""

from __future__ import annotations

import zipfile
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
    selected = selected.merge(sources, on="entry_pdb_id", how="left", validate="many_to_one")
    if selected[["source_mmcif_major_revision", "source_mmcif_minor_revision"]].isna().any().any():
        raise ValueError("matching entries are missing source revision metadata")
    if selected["system_id"].duplicated().any():
        raise ValueError("matching annotation rows must have unique system_id values")
    return selected[_OUTPUT].sort_values(["entry_pdb_id", "system_id"], kind="stable").reset_index(drop=True)


def metadata_filters(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return broad single-protein entries, qualifying annotations and source revisions."""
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

    one_protein_chains = chains[
        ~chains["entry_pdb_id"].duplicated(keep=False) & chains["chain_receptor_type"].eq("protein")
    ]

    broad = metadata[
        metadata["entry_source_taxonomy_ids"].map(lambda ids: len(ids) > 0 and set(ids) == {9606})
        & metadata["entry_oligomeric_state"].eq("monomeric")
        & metadata["entry_determination_method"].str.upper().eq("X-RAY DIFFRACTION")
        & metadata["entry_resolution"].gt(0)
        & metadata["entry_resolution"].le(2.5)
    ]
    broad = broad.merge(
        one_protein_chains[["entry_pdb_id", "chain_length"]],
        on="entry_pdb_id",
        how="inner",
        validate="one_to_one",
    )

    qualifying = annotations[
        annotations["system_receptor_type"].eq("protein")
        & annotations["system_num_protein_chains"].eq(1)
        & annotations["system_num_ligand_chains"].eq(1)
        & annotations["system_num_covalent_ligands"].eq(0)
        & annotations["system_pass_validation_criteria"].eq(True)
        & annotations["ligand_is_proper"].eq(True)
    ]
    return broad, qualifying, sources
