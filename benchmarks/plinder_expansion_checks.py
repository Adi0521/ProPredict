"""Apply the same position, companion and terminal checks to the PLINDER expansion."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd

from benchmarks.component_roles import _deposit, component_record, read_annotations
from benchmarks.reference_positions import position_map
from benchmarks.reference_termini import terminal_evidence
from benchmarks.reference_tiers import AUDIT_DIR


def check_record(task, root):
    row, annotations = task
    entry = row["entry_pdb_id"]
    major, minor = row["major"], row["minor"]
    name = f"pdb_0000{entry}_xyz_v{major}-{minor}.cif.gz"
    cif = _deposit(root, "other-single", entry, name, major, minor, "")
    key, notes = row["system_id"], row["review_notes"]
    out = dict(system_id=key, review_notes=notes)
    try:
        role = component_record("other-single", key, notes, cif, annotations)
        out.update(
            component_route=role["review_route"], target_cofactor=role["target_cofactor"], companions=role["companions"]
        )
    except ValueError as exc:
        out.update(component_route="component_hold", component_error=str(exc))
    try:
        positions = position_map(cif)
        out["observed"] = len(positions)
        if len(positions) > row["chain_length"] or (
            (len(positions) != row["chain_length"]) != ("terminal_missing" in notes.split("|"))
        ):
            raise ValueError("changed terminal coverage")
        if "terminal_missing" in notes.split("|"):
            info = terminal_evidence(cif, positions)
            out.update(terminal_route=info.pop("route"), **info)
        else:
            out.update(terminal_route="complete")
    except ValueError as exc:
        out.update(terminal_route="mapping_hold", mapping_error=str(exc))
    return out


def review(root: Path, workers=1):
    ledger = pd.read_csv(AUDIT_DIR / "plinder-expansion-review.csv", keep_default_na=False)
    selected = ledger[ledger.source_tier.eq("primary_review")]
    if selected.empty or ledger.system_id.duplicated().any():
        raise ValueError("missing or duplicate expansion systems")
    annotations = read_annotations(root, selected.entry_pdb_id.unique().tolist())
    by_entry = dict(list(annotations.groupby("entry_pdb_id")))
    tasks = [(row, by_entry[row["entry_pdb_id"]]) for row in selected.to_dict("records")]
    run = partial(check_record, root=root)
    if workers == 1:
        results = list(map(run, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run, tasks, chunksize=5))
    return pd.DataFrame(results).convert_dtypes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    review(args.root, args.workers).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
