"""Reproduce the other-single-taxon PLINDER review from cached public archives."""

import argparse
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyarrow.parquet as pq

from benchmarks.plinder_review import assess, load_records
from benchmarks.reference_tiers import AUDIT_DIR


def expansion_records(root: Path):
    """Use the revised release screen, preserving every system in this stratum."""
    records = load_records(root, revised=True)
    selected = records[records.taxonomy.eq("other_single") & records.route.eq("source_review")].copy()
    history = pd.read_csv(AUDIT_DIR / "plinder-review.csv", dtype=str, keep_default_na=False)
    if selected.empty or selected.system_id.duplicated().any():
        raise ValueError("expected distinct expansion systems")
    if selected.system_id.isin(history.system_id).any() or selected.entry_pdb_id.isin(history.entry_pdb_id).any():
        raise ValueError("overlap with historical PLINDER review")
    if (
        not selected.entry_pdb_id.str.fullmatch("[a-z0-9]{4}").all()
        or not selected.ligand_asym_id.str.fullmatch("[a-zA-Z0-9]+").all()
    ):
        raise ValueError("invalid expansion file identity")
    versions = selected[["entry_pdb_id", "source_mmcif_major_revision", "source_mmcif_minor_revision"]]
    if versions.isna().any().any() or versions.drop_duplicates().entry_pdb_id.duplicated().any():
        raise ValueError("missing or conflicting revision")
    return selected.sort_values("system_id").reset_index(drop=True)


def extract_ligands(records, folder: Path):
    """Use only the exact accession and asymmetric chain. Never overwrite differing bytes."""
    wanted = defaultdict(set)
    for r in records.itertuples():
        wanted[r.entry_pdb_id[1:3]].add((r.entry_pdb_id, r.ligand_asym_id))
    output = folder / "plinder-sdf"
    output.mkdir(exist_ok=True)
    for shard, pairs in sorted(wanted.items()):
        table = pq.read_table(folder / "shards" / f"{shard}.parquet", columns=["pdb_id", "ligand_asym_id", "sdf"])
        found = {}
        for row in table.to_pylist():
            key = (row["pdb_id"], row["ligand_asym_id"])
            if key not in pairs:
                continue
            if key in found or not row["sdf"]:
                raise ValueError(f"ambiguous or empty ligand file for {key}")
            found[key] = row["sdf"]
        if found.keys() != pairs:
            raise ValueError(f"missing ligand identities in shard {shard}")
        for (entry, label), sdf in found.items():
            path = output / f"{entry}_{label}.sdf"
            if path.exists():
                if path.read_bytes() != sdf:
                    raise ValueError(f"conflicting ligand for {entry} {label}")
            else:
                path.write_bytes(sdf)


def review(records, folder: Path, workers: int):
    rows = [SimpleNamespace(**r) for r in records.to_dict("records")]
    run = partial(assess, root=folder, exact_revision=True)
    if workers == 1:
        return pd.DataFrame([run(row) for row in rows])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return pd.DataFrame(list(pool.map(run, rows, chunksize=8)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--extract", action="store_true", help="Extract exact SDFs from cached PLINDER parquet shards")
    parser.add_argument("--queue", action="store_true", help="Print input identities without inspecting coordinates")
    args = parser.parse_args()
    if args.workers < 1 or (args.queue and args.extract):
        parser.error("choose positive workers and at most one input preparation option")
    selected = expansion_records(args.root)
    folder = args.root / "other-single"
    if args.queue:
        selected[
            [
                "system_id",
                "entry_pdb_id",
                "ligand_asym_id",
                "source_mmcif_major_revision",
                "source_mmcif_minor_revision",
            ]
        ].to_csv(sys.stdout, index=False)
    elif args.extract:
        extract_ligands(selected, folder)
    else:
        review(selected, folder, args.workers).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
