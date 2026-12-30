"""Print reviewed cross-baseline ligand pairs in the 50-to-70 score band."""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

from scipy.sparse import triu

from benchmarks.ligand_link_audit import load_nodes, load_scores
from benchmarks.review_bridges import BASELINE, read_rows
from benchmarks.review_groups import connected_groups

FIELDS = ("pair_id", "node_a", "node_b", "ccd_a", "ccd_b", "row_a", "row_b", "group_a", "group_b", "score")


def pair_ledger(rows, nodes, graph):
    """Return sorted record-pair rows for reviewed links crossing BASELINE groups."""
    groups = connected_groups(rows, BASELINE)
    rows_by_node = defaultdict(list)
    for row_id, node in nodes.items():
        rows_by_node[node].append(row_id)

    reviewed_nodes = sorted(rows_by_node)
    local = graph[reviewed_nodes, :][:, reviewed_nodes]
    edges = triu(local, k=1, format="coo")
    records = []
    for i, j, score in zip(edges.row, edges.col, edges.data, strict=True):
        if not 50 <= score < 70:
            continue
        node_a, node_b = reviewed_nodes[i], reviewed_nodes[j]
        for row_a in sorted(rows_by_node[node_a]):
            for row_b in sorted(rows_by_node[node_b]):
                if groups[row_a] == groups[row_b]:
                    continue
                records.append((node_a, node_b, row_a, row_b, float(score)))

    node_pairs = sorted({(record[0], record[1]) for record in records})
    pair_ids = {pair: f"P{index:02d}" for index, pair in enumerate(node_pairs, 1)}
    records.sort(key=lambda record: (record[0], record[1], record[2], record[3]))
    return [
        {
            "pair_id": pair_ids[(node_a, node_b)],
            "node_a": node_a,
            "node_b": node_b,
            "ccd_a": rows[row_a].get("ccd", ""),
            "ccd_b": rows[row_b].get("ccd", ""),
            "row_a": row_a,
            "row_b": row_b,
            "group_a": groups[row_a],
            "group_b": groups[row_b],
            "score": score,
        }
        for node_a, node_b, row_a, row_b, score in records
    ]


def main(sources):
    rows = read_rows()
    nodes, size = load_nodes(sources, rows)
    ledger = pair_ledger(rows, nodes, load_scores(sources / "retained.parquet", size))
    writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(ledger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    main(parser.parse_args().sources)
