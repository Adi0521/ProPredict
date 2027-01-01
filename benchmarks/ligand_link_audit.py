"""Audit observed links in the published PLINDER score graph. No coordinates or predictions."""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix, triu
from scipy.sparse.csgraph import connected_components

from benchmarks.review_bridges import BASELINE, FIXED, read_rows
from benchmarks.review_groups import PROTEIN, connected_groups

SCORES = ["query_ligand_id", "target_ligand_id", "tanimoto_similarity_ecfp4_1024"]


def load_nodes(sources, rows):
    """Resolve only the labelled instances, keeping the complete release ID space."""
    data = pq.read_table(sources / "annotation_table.parquet", columns=["ligand_id", "ligand_smiles_id"]).to_pandas()
    ids = data.ligand_smiles_id.dropna().unique()
    if not np.array_equal(np.sort(ids), np.arange(len(ids))):
        raise ValueError("expected contiguous release node IDs")
    selected = data[data.ligand_id.isin({r["ligand_id"] for r in rows.values()} - {""})]
    if selected.ligand_id.duplicated().any() or selected.ligand_smiles_id.isna().any():
        raise ValueError("ambiguous release ligand mapping")
    lookup = selected.set_index("ligand_id").ligand_smiles_id.astype(int).to_dict()
    nodes = {}
    for key, row in rows.items():
        ligand = row["ligand_id"]
        if not ligand and not row["ligand_50"] and not row["ligand_70"]:
            continue
        if ligand not in lookup or not row["ligand_50"] or not row["ligand_70"]:
            raise ValueError("incomplete release ligand mapping")
        nodes[key] = lookup[ligand]
    return nodes, len(ids)


def load_scores(path, size):
    """Stream the two directions, retaining the score band needed by this comparison."""
    chunks = []
    for batch in pq.ParquetFile(path).iter_batches(262144, columns=SCORES):
        left, right, scores = (col.to_numpy() for col in batch.columns)
        if not np.all((scores >= 0) & (scores <= 100)):
            raise ValueError("invalid similarity")
        if not np.all((left >= 0) & (left < size) & (right >= 0) & (right < size)):
            raise ValueError("unknown ligand node")
        keep = (scores >= 50) & (left != right)
        chunks.append((left[keep], right[keep], scores[keep]))
    a, b, w = (np.concatenate(part) for part in zip(*chunks, strict=True))
    del chunks
    graph = csr_matrix((w, (a, b)), shape=(size, size))
    if graph.nnz != len(w) or (graph != graph.T).nnz:
        raise ValueError("expected unique, reciprocal scores at or above 50")
    return graph


def _check_partition(rows, nodes, components, field):
    """Require a bijection between observed component IDs and the release labels."""
    pairs = {(components[node], rows[key][field]) for key, node in nodes.items()}
    if len(pairs) != len({a for a, _ in pairs}) or len(pairs) != len({b for _, b in pairs}):
        raise ValueError(f"cannot reproduce {field} assignments")


def _primary_count(rows, fields):
    groups = connected_groups(rows, fields)
    return len({groups[key] for key, row in rows.items() if row["tier"] == "primary_review"})


def audit(rows, nodes, graph):
    """Compare full release components and paths restricted to reviewed nodes."""
    keys = list(nodes)
    ids = np.array(list(nodes.values()), dtype=int)
    unique, inverse = np.unique(ids, return_inverse=True)
    local = graph[unique, :][:, unique]
    result = {"mapped_rows": len(keys), "reviewed_nodes": len(unique), "release_nodes": graph.shape[0]}
    for cutoff in (70, 50):
        field = f"ligand_{cutoff}"
        _, full = connected_components(graph >= cutoff, directed=False)
        _check_partition(rows, nodes, full, field)
        sizes = Counter(full[unique])
        largest = max(sizes, key=sizes.get)
        result[f"largest_reviewed_component_{cutoff}_release_nodes"] = int(np.count_nonzero(full == largest))
        result[f"largest_reviewed_component_{cutoff}_reviewed_nodes"] = int(np.count_nonzero(full[unique] == largest))
        _, labels = connected_components(local >= cutoff, directed=False)
        restricted = {key: dict(row) for key, row in rows.items()}
        for key, label in zip(keys, labels[inverse], strict=True):
            restricted[key]["local"] = str(label)
        result[f"primary_release_{cutoff}"] = _primary_count(rows, FIXED + (field,))
        result[f"primary_reviewed_paths_{cutoff}"] = _primary_count(restricted, FIXED + ("local",))
        if cutoff == 50:
            result["primary_release_70_plus_reviewed_50"] = _primary_count(restricted, BASELINE + ("local",))

    # Count unordered pairs of records and distinct node pairs separately.
    protein = connected_groups(rows, PROTEIN)
    starting = connected_groups(rows, BASELINE)
    band = triu(local[inverse, :][:, inverse], k=1, format="coo")
    pairs = [(keys[i], keys[j]) for i, j, w in zip(band.row, band.col, band.data, strict=True) if 50 <= w < 70]
    cross = [(i, j) for i, j in pairs if protein[i] != protein[j]]
    bridges = [(i, j) for i, j in pairs if starting[i] != starting[j]]
    for name, subset in (("band", pairs), ("cross_protein", cross), ("cross_starting_groups", bridges)):
        result[name + "_row_pairs"] = len(subset)
        result[name + "_node_pairs"] = len({tuple(sorted((nodes[i], nodes[j]))) for i, j in subset})
    result["distinct_starting_group_pairs"] = len({tuple(sorted((starting[i], starting[j]))) for i, j in bridges})
    counts = Counter(sum(rows[k]["tier"] == "primary_review" for k in pair) for pair in bridges)
    for count in (0, 1, 2):
        result[f"bridge_pairs_with_{count}_primary_rows"] = counts[count]
    for label, count in sorted(Counter(rows[i]["ligand_50"] for i, _ in bridges).items()):
        result[f"bridge_pairs_in_{label}"] = count
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    root = parser.parse_args().sources
    rows = read_rows()
    nodes, size = load_nodes(root, rows)
    metrics = audit(rows, nodes, load_scores(root / "retained.parquet", size))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["measure", "count"])
    writer.writerows(metrics.items())
