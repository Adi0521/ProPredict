"""Compare FoldBench native interface files with the pinned source evidence offline."""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from benchmarks.foldbench_queue import screen
from benchmarks.plinder_review import _read_source, assess

SITE_COLUMNS = "label_asym_id label_seq_id label_comp_id label_atom_id type_symbol label_alt_id occupancy Cartn_x Cartn_y Cartn_z".split()


def _sites(cif, chain):
    columns = [cif["_atom_site." + field] for field in SITE_COLUMNS]
    sites = {}
    for label, seq, comp, atom, element, alt, *values in zip(*columns, strict=True):
        if label != chain or element.upper() in {"H", "D"}:
            continue
        key = (seq, comp, atom, element, alt)
        if key in sites:
            raise ValueError("ambiguous native atom site")
        sites[key] = np.array(values, dtype=float)
    return sites


def check_native(native, deposit, protein, ligand, ccd):
    """Compare author-independent site keys, occupancy and unmodified positions."""
    counts = []
    for chain in (protein, ligand):
        observed, expected = _sites(native, chain), _sites(deposit, chain)
        if not observed or observed.keys() != expected.keys():
            raise ValueError("native site mismatch")
        if chain == ligand and {key[1] for key in observed} != {ccd}:
            raise ValueError("wrong native component")
        for key, site in observed.items():
            if site[0] != expected[key][0] or not np.allclose(site[1:], expected[key][1:], rtol=0, atol=0.002):
                raise ValueError("native occupancy or coordinate mismatch")
        counts.append(len(observed))
    return counts


def review(root):
    sources = root / "sources"
    files = root / "foldbench"
    roster = screen(sources)
    selected = roster[roster.reason_code == "matched"]
    annotations = pd.read_parquet(
        sources / "annotation_table.parquet",
        columns=[
            "system_id",
            "ligand_asym_id",
            "system_biounit_id",
            "ligand_instance",
            "system_protein_chains_asym_id",
            "ligand_num_heavy_atoms",
            "ligand_ccd_code",
        ],
        filters=[("system_id", "in", selected.system_id.tolist())],
    )
    records = selected.merge(annotations, on=["system_id", "ligand_ccd_code"], how="left", validate="1:1")
    if records.isna().any().any():
        raise ValueError("incomplete matched interface metadata")
    results = []
    for row in records.itertuples():
        if not re.fullmatch(r"[a-z0-9]{4}-assembly[0-9]+", row.pdb_id):
            raise ValueError("invalid assembly ID")
        result = assess(row, files)
        name = f"pdb_0000{result['entry_pdb_id']}_xyz_v{result['major']}-{result['minor']}.cif.gz"
        deposit = _read_source(files / "plinder-deposits" / name)
        native = MMCIF2Dict(str(files / "native" / (row.pdb_id + ".cif")))
        protein_count, ligand_count = check_native(
            native, deposit, row.native_chain_id_1, row.native_chain_id_2, row.foldbench_ligand_ccd_code
        )
        results.append(dict(**result, native_protein_sites=protein_count, native_ligand_sites=ligand_count))
    return pd.DataFrame(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    review(parser.parse_args().root).to_csv(sys.stdout, index=False)
