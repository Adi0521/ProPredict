# Why 586 candidates share one review group · Issue #13

December 31, 2026. This diagnostic follows the [four-roster screen](pocket-unified-screen.md).
It changes no filters, reference labels, enrollment, grouping policy or split.
The study requires related systems to stay together across partitions.
All comparisons here use the same 613 primary-review records and no predictions.

## Step 1 · Reproduce the graph and distinguish shared labels from paths

The [audit](../benchmarks/pocket_group_audit.py) reads the frozen grouping
inputs and evidence keys, checks the release and history digests, and
resolves aliases by ligand instance. It rebuilds connected components
independently with a sparse graph. Every nonblank label has a vertex
specific to its field. A shared accession, component code, sequence
representative, structure representative, pocket 50 component or ligand
70 component suffices. Also include nine retained historical record
pairs and 280 expansion pairs from the existing ligand review policy.
The 4,110 direct records and 174 additional historical records give 4,284
vertices before adding labels. All 4,110 assignments and the 613 current
primary memberships matched the stored tables.

Among the [171,405 unordered pairs](pocket-group-pairs.csv) in the largest
group, 16,407 share a label, another 11 have an explicit link, and 154,987
(90.4%) require at least one intermediate record. Count each pair once,
giving shared labels precedence. This describes the recorded graph.
A release component can itself contain indirect links through systems
outside our screen. The explicit ledger only includes selected pairs
crossing the initial groups. Absence of a direct graph edge does not
establish biological dissimilarity or independence.

From the repository root with the same offline snapshot and environment
as the screen, reproduce the comparison with

```sh
export PYTHONPATH=.venv/pocket-deps
python -m benchmarks.pocket_group_audit captures/pilot13 > pairs.csv
cmp pairs.csv Process/pocket-group-pairs.csv
```

Five synthetic tests check namespaces, missing labels, overlapping evidence,
unknown endpoints, component names and paths through non-primary rows.
