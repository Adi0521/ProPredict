"""Join published PLINDER grouping labels to the two review ledgers, offline."""

import argparse
import sys
from pathlib import Path

import pandas as pd

from benchmarks.review_groups import connected_groups

AUDITS = Path(__file__).resolve().parents[1] / "Process"
METRICS = {"pocket": "pocket_qcov", "ligand": "tanimoto_similarity_ecfp4_1024"}
CLUSTERS = {
    f"{metric}__{cutoff}__ligand__reciprocal_component": f"{name}_{cutoff}"
    for name, metric in METRICS.items()
    for cutoff in (50, 70, 90)
}
PROTEIN = ("sequence", "structure")
EXACT = ("entry", "ccd")
BASELINE = EXACT + PROTEIN + ("pocket_50", "ligand_50")


def _match_reviews(new, historical, annotations):
    """Select one annotated ligand by system ID or historical accession plus CCD."""
    a = annotations.copy()
    a["entry"] = a.system_id.str[:4]
    a["ccd"] = a.ligand_ccd_code
    a["historical_id"] = a.entry.str.upper() + "_" + a.ccd
    a["ligand_id"] = (
        a.entry + "__" + a.system_biounit_id + "__" + a.ligand_instance.astype(str) + "." + a.ligand_asym_id
    )
    new = new.rename(columns={"entry_pdb_id": "entry", "source_tier": "tier"}).copy()
    new["row_id"] = new.system_id
    new["source"] = "plinder"
    new = new.merge(a[a.system_id.isin(new.system_id)], on=["entry", "system_id"], how="left", validate="1:1")
    if new.ligand_id.isna().any():
        raise ValueError("missing reviewed PLINDER system")
    old = historical.rename(columns={"source_id": "row_id", "declared_positions": "chain_length"}).copy()
    old["entry"] = old.row_id.str[:4].str.lower()
    old["ccd"] = old.row_id.str[5:]
    old["source"] = "historical"
    old["major"] = 1
    old = old.merge(
        a[a.historical_id.isin(old.row_id)],
        left_on=["row_id", "entry", "ccd"],
        right_on=["historical_id", "entry", "ccd"],
        how="left",
        validate="1:1",
    )
    rows = pd.concat([new, old], ignore_index=True)
    if (
        rows.row_id.duplicated().any()
        or rows.ccd.isna().any()
        or not rows.tier.isin(["primary_review", "sensitivity_review", "unresolved"]).all()
    ):
        raise ValueError("invalid review ledger")
    return rows


def _protein_labels(rows, chain_table, name):
    """Both ledgers contain only single-protein accessions. Fail on ambiguity."""
    chains = chain_table[chain_table.entry_pdb_id.isin(rows.entry)].copy()
    chains[name] = chains.representative_entry_pdb_id + "." + chains.representative_chain_asym_id
    chains = chains.rename(columns={"entry_pdb_id": "entry", "chain_asym_id": "chain"})
    keys = ["entry", "chain"] if "chain" in rows else ["entry"]
    if chains.entry.duplicated().any():
        raise ValueError("expected a single protein chain per reviewed accession")
    joined = rows.merge(chains[["entry", "chain", name]], on=keys, how="left", validate="m:1", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("missing or inconsistent protein chain")
    return joined.drop(columns="_merge")


def load_labels(sources: Path, audits: Path = AUDITS):
    new = pd.read_csv(audits / "plinder-review.csv", keep_default_na=False)
    historical = pd.read_csv(audits / "pocket-review-tiers.csv", keep_default_na=False)
    a = pd.read_parquet(sources / "annotation_identity.parquet")
    a = a[a.system_id.isin(new.system_id) | a.system_id.str[:4].isin(historical.source_id.str[:4].str.lower())]
    rows = _match_reviews(new, historical, a)
    for name in PROTEIN:
        rows = _protein_labels(rows, pd.read_parquet(sources / f"{name}.parquet"), name)
    for row in rows[rows.system_id.notna()].itertuples():
        chains = row.system_protein_chains_asym_id
        if row.ligand_id.split("__")[-1] not in row.system_id.split("__")[-1].split("_"):
            raise ValueError("ligand instance differs from annotation")
        if len(chains) != 1 or chains[0].split(".")[-1] != row.chain:
            raise ValueError("protein chain differs from annotation")
    ligands = pd.read_parquet(sources / "ligand_clusters.parquet", columns=["ligand_id", *CLUSTERS]).rename(
        columns=CLUSTERS
    )
    if ligands.ligand_id.isna().any():
        raise ValueError("missing ligand cluster key")
    rows = rows.merge(ligands, on="ligand_id", how="left", validate="m:1")
    versions = pd.read_parquet(
        sources / "entry_sources.parquet", columns=["entry_pdb_id", "source_mmcif_major_revision"]
    )
    rows = rows.merge(
        versions.rename(columns={"entry_pdb_id": "entry", "source_mmcif_major_revision": "release_major"}),
        on="entry",
        how="left",
        validate="m:1",
    )
    rows["review_major"] = rows.major.astype(int)
    if (
        rows.release_major.isna().any()
        or (rows.release_major[rows.source == "plinder"] != rows.review_major[rows.source == "plinder"]).any()
    ):
        raise ValueError("missing or mismatched release revision")
    columns = [
        "row_id",
        "source",
        "tier",
        "chain_length",
        "review_major",
        "release_major",
        "entry",
        "chain",
        "ccd",
        "ligand_id",
        *PROTEIN,
        *CLUSTERS.values(),
    ]
    labels = rows[columns].fillna("").set_index("row_id").sort_index()
    labels["joint_50"] = pd.Series(connected_groups(labels.to_dict("index"), BASELINE))
    return labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    load_labels(parser.parse_args().sources).to_csv(sys.stdout)
