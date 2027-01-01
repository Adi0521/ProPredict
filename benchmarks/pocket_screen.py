"""Replay the four-roster reference screen offline, without model inference."""

import argparse
import json
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import pandas as pd

from benchmarks.component_roles import read_annotations
from benchmarks.screen_cache import file_digest, fingerprint, read_cache, write_cache
from benchmarks.screen_evidence import evaluate, resolve_files
from benchmarks.screen_policy import load_policy
from benchmarks.screen_queue import backlog, grouping_inputs, groups, prioritize
from benchmarks.screen_roster import roster

INPUTS = (
    "entry_metadata.parquet",
    "entry_chains.selected.parquet",
    "entry_sources.parquet",
    "annotation_table.review.parquet",
    "annotation_table.parquet",
    "foldbench.csv",
)
EVIDENCE_MODULES = (
    "plinder_review",
    "screen_evidence",
    "component_roles",
    "reference_positions",
    "reference_termini",
    "deposit_coverage",
    "pocket_geometry",
    "pocket_receptor",
    "screen_policy",
    "reference_tiers",
)


def provenance(root, policy):
    files = [root / "posebusters.zip", *(root / "sources" / name for name in INPUTS)]
    return dict(
        inputs={str(p.relative_to(root)): file_digest(p) for p in files},
        policy=policy.digest,
        python=platform.python_version(),
        packages={p: version(p) for p in ("pandas", "pyarrow", "numpy", "rdkit", "biopython", "pydantic")},
        evidence_code={name: file_digest(Path(__file__).with_name(name + ".py")) for name in EVIDENCE_MODULES},
    )


def check(job, *, root, policy, context, cache):
    row, annotations = job
    paths = resolve_files(root, row)
    data = asdict(row)
    data.update(deposit_sha256=file_digest(paths[0]), ligand_sha256=file_digest(paths[1]))
    key = fingerprint([context, data])
    evidence = read_cache(cache, key) if cache else None
    hit = evidence is not None
    if not hit:
        evidence = evaluate(row, paths, annotations, policy)
        if cache:
            write_cache(cache, key, evidence)
    data["system_protein_chains_asym_id"] = row.system_protein_chains_asym_id[0]
    return dict(**data, **dict(sorted(evidence.items())), evidence_key=key), hit


def screen(root, candidates, policy, metadata, workers, cache):
    annotations = read_annotations(root, sorted({r.entry_pdb_id for r in candidates}))
    by_entry = dict(tuple(annotations.groupby("entry_pdb_id")))
    jobs = ((row, by_entry[row.entry_pdb_id]) for row in candidates)
    work = partial(check, root=root, policy=policy, context=fingerprint(metadata), cache=cache)
    if workers == 1:
        results = list(map(work, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(work, jobs, chunksize=12))
    return pd.DataFrame([r for r, _ in results]).sort_values("system_id"), sum(hit for _, hit in results)


def summarize(ledger, evidence):
    direct = ledger[ledger.route.eq("direct")]
    keys = ["source", "source_id", "system_id"]
    if evidence.system_id.duplicated().any() or set(direct[keys].itertuples(index=False, name=None)) != set(
        evidence[keys].itertuples(index=False, name=None)
    ):
        raise ValueError("direct evidence does not match roster")
    counts = ledger.groupby(["source", "route", "reason"]).size().reset_index(name="records")
    counts["stage"] = "metadata"
    tiers = evidence.groupby(["source", "source_tier"]).size().reset_index(name="records")
    tiers["stage"] = "evidence"
    tiers["reason"] = ""
    return pd.concat([counts, tiers.rename(columns={"source_tier": "route"})], ignore_index=True)[
        ["stage", "source", "route", "reason", "records"]
    ]


def run(root, output, policy, workers, cache):
    start = monotonic()
    metadata = provenance(root, policy)
    ledger, candidates = roster(root, policy)
    if not candidates:
        raise ValueError("no direct records to review")
    print(f"{len(ledger)} inputs, {len(candidates)} direct matches", file=sys.stderr, flush=True)
    evidence, hits = screen(root, candidates, policy, metadata, workers, cache)
    summary = summarize(ledger, evidence)
    labels = groups(evidence, root / "sources", policy)
    queue = prioritize(evidence, labels, policy)
    pending = backlog(ledger, evidence, policy)
    output.mkdir(parents=True, exist_ok=True)
    queue.to_csv(output / "review_queue.csv", index=False)
    queue[queue.group_order.eq(1)].to_csv(output / "first_reviews.csv", index=False)
    pending.to_csv(output / "backlog.csv", index=False)
    evidence[["system_id"]].assign(review_group=evidence.system_id.map(labels)).to_csv(
        output / "groups.csv", index=False
    )
    grouping = grouping_inputs(root / "sources")
    grouping["policy"] = policy.digest
    grouping["evidence_set"] = fingerprint(evidence.evidence_key.tolist())
    (output / "grouping.json").write_text(json.dumps(grouping, sort_keys=True, indent=2) + "\n")
    summary.to_csv(output / "summary.csv", index=False)
    evidence[evidence.source.ne("plinder")].to_csv(output / "named.csv", index=False)
    ledger.sort_values(["source", "source_id"]).to_csv(output / "ledger.csv", index=False)
    evidence.to_csv(output / "evidence.csv", index=False)
    metadata["evidence_set"] = fingerprint(evidence.evidence_key.tolist())
    (output / "provenance.json").write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n")
    print(f"{hits} cache hits, {monotonic() - start:.1f}s elapsed", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    local = args.root / "unified"
    run(
        args.root,
        args.output or local / "results",
        load_policy(args.policy),
        args.workers,
        None if args.no_cache else local / "cache",
    )


if __name__ == "__main__":
    main()
