"""Check a proposed pilot manifest against the complete frozen review graph."""

import argparse
import json
from pathlib import Path

import pandas as pd

from benchmarks.pilot_manifest import GROUP_FIELDS, PilotManifest
from benchmarks.pocket_dimensions import dimensions
from benchmarks.pocket_group_audit import frozen_graph
from benchmarks.review_groups import connected_groups


def check_splits(manifest, groups, mapping=None):
    """Allow stricter declared grouping, but never split or overcount a known component."""
    systems = {s.system_id: s for s in manifest.systems}
    if mapping is None:
        mapping = {k: k for k in systems}
    if set(mapping) != set(systems) or len(set(mapping.values())) != len(systems):
        raise ValueError("expected a one-to-one mapping covering exactly the planned IDs")
    unknown = set(mapping.values()) - set(groups.index)
    if unknown:
        raise ValueError(f"unmapped review systems, update the graph before assigning splits: {sorted(unknown)}")
    declared = connected_groups({k: s.model_dump() for k, s in systems.items()}, GROUP_FIELDS)
    occupied = {}
    for key, system in systems.items():
        group = groups.at[mapping[key], "joint"]
        if not isinstance(group, str) or not group.strip():
            raise ValueError("missing joint group")
        first = occupied.setdefault(group, key)
        if systems[first].split != system.split:
            raise ValueError(f"frozen group spans multiple splits: {first}, {key}")
        if declared[first] != declared[key]:
            raise ValueError(f"manifest counts members of one frozen group separately: {first}, {key}")
    return dict(
        status="consistent" if systems else "empty_plan",
        systems=len(systems),
        joint_groups=len(occupied),
        declared_groups=len(set(declared.values())),
    )


def read_mapping(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if set(frame.columns) != {"system_id", "review_system_id"} or frame.system_id.duplicated().any():
        raise ValueError("expected unique system_id and review_system_id columns")
    return frame.set_index("system_id").review_system_id.to_dict()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("pilot_manifest_v1.json"))
    parser.add_argument("--mapping", type=Path, help="CSV mapping runtime system_id to review_system_id")
    args = parser.parse_args()
    manifest = PilotManifest.model_validate_json(args.manifest.read_bytes())
    mapping = read_mapping(args.mapping) if args.mapping else None
    result = check_splits(manifest, dimensions(frozen_graph(args.root)), mapping)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
