"""Small offline helpers for grouping reviewed rows by shared labels."""

from collections.abc import Mapping

PROTEIN = ("sequence", "structure")
EXACT = ("entry", "ccd")
BASELINE = EXACT + PROTEIN + ("pocket_50", "ligand_50")


def connected_groups(rows: Mapping[str, Mapping[str, str]], fields: tuple[str, ...]) -> dict[str, str]:
    """Map every row ID to its component's lexicographically smallest ID.

    Rows connect when they share a nonblank label in the same field. Fields are
    separate namespaces, while links through intermediate rows are transitive.
    """
    parent = {row_id: row_id for row_id in rows}

    def find(row_id: str) -> str:
        while parent[row_id] != row_id:
            parent[row_id] = parent[parent[row_id]]
            row_id = parent[row_id]
        return row_id

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    first_by_label: dict[tuple[str, str], str] = {}
    for row_id, values in rows.items():
        for field in fields:
            label = values.get(field, "")
            if not label.strip():
                continue
            key = (field, label)
            if key in first_by_label:
                union(row_id, first_by_label[key])
            else:
                first_by_label[key] = row_id

    members_by_root: dict[str, list[str]] = {}
    for row_id in rows:
        members_by_root.setdefault(find(row_id), []).append(row_id)
    canonical_by_root = {root: min(members) for root, members in members_by_root.items()}
    return {row_id: canonical_by_root[find(row_id)] for row_id in rows}
