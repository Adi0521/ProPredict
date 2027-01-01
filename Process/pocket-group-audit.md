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

## Step 2 · Separate the effects of rules and intermediate records

The [rule comparison](pocket-group-ablations.csv) deletes links from the
frozen graph. It never recomputes the selection of explicit pairs after
a deletion. This isolates the contribution of recorded edges. A fresh
curation under another policy could select different pairs. In every
row, count only groups containing at least one of the same 613 primary
reviews. Also follow the original 586 to see exactly how they fragment.

| Comparison | Groups with primary reviews | Largest primary count |
|---|---:|---:|
| Current rules and all 4,284 records | 25 | 586 |
| Omit 174 historical-only records | 25 | 586 |
| Keep only the 613 primary records as graph vertices | 56 | 460 |
| Omit pocket 50 | 78 | 447 |
| Omit ligand 70 | 35 | 544 |
| Omit all explicit pairs | 38 | 564 |
| Omit ligand similarity and explicit pairs, keep identical codes | 50 | 520 |
| Keep accession, protein and pocket links | 108 | 103 |
| Keep accession, identical codes, ligand 70 and explicit pairs | 307 | 146 |
| Keep accession and protein representatives | 286 | 35 |

The single largest effect among individual fields comes from pocket 50.
The bigger effect comes from combining dimensions. Neither the protein
and pocket graph nor the ligand graph has a group remotely as large as
their union. Even without the 289 explicit ligand pairs, 564 reviews
stay together. Dropping the 174 historical-only records leaves the
current primary partition intact. Dropping all non-primary records breaks
the original group into 32 pieces, but one still contains 460 reviews.
This last comparison still uses release labels built on a larger population.

An unchanged total after removing one field can reflect redundant evidence.
For example, removing identical ligand codes alone leaves the largest group
at 586. Removing those codes after removing ligand similarity and explicit
pairs takes it from 520 to 103. The effects cannot be added together.

```sh
python -m benchmarks.pocket_group_audit captures/pilot13 --report ablations > ablations.csv
cmp ablations.csv Process/pocket-group-ablations.csv
```

Six focused tests passed, including a synthetic graph where two different
intermediate rows disappear in successive scope restrictions.

## Step 3 · Check individual labels and the proposed cutoff alternatives

The [individual label comparison](pocket-group-labels.csv) removes one
repeated label at a time from the original largest group. It keeps all
records, other labels and explicit edges. Of 1,987 repeated labels, only
30 disconnect any of the 586 primary records from one another. The
largest change comes from pocket 50 label `c4`. Its 193 records include
43 primary reviews. Removing that label splits the original group into
six parts, with 568 reviews still together. The more common pocket 50
label `c3` touches 1,036 records and leaves 574 of the 586 together.
The 52 primary records sharing the HEM code have other connecting
paths even when that code is omitted. Frequency alone is a poor guide
to which links matter.

The [cutoff comparison](pocket-group-cutoffs.csv) repeats the previously
explored [release cutoffs](pocket-overlap.md) on the expanded roster.
Here are the results with the historical and expansion pairs held fixed.
All accession, component code and protein labels stay in place.

| Pocket / ligand | Primary groups | Largest primary count | Currently shared-label primary pairs separated |
|---|---:|---:|---:|
| 50 / 70, current | 25 | 586 | 0 |
| 70 / 70 | 39 | 559 | 254 |
| 90 / 70 | 62 | 488 | 1,885 |
| 90 / 90 | 82 | 398 | 5,126 |

The last column counts unordered pairs among the 16,410 primary pairs
sharing any current label. A separation creates a potential cross-partition
link to investigate. It does not establish leakage. The CSV also reports
release-only variants and counts separated explicit edges across the
entire graph. Even 50 / 70 on release labels alone separates 287 of 289
recorded edges. These comparisons leave the original review decisions
fixed and do not discover new edges exposed by changing the cutoffs.

```sh
python -m benchmarks.pocket_group_audit captures/pilot13 --report labels > labels.csv
python -m benchmarks.pocket_group_audit captures/pilot13 --report cutoffs > cutoffs.csv
cmp labels.csv Process/pocket-group-labels.csv
cmp cutoffs.csv Process/pocket-group-cutoffs.csv
```

### Decision for the pilot

Keep the existing joint groups as a conservative cross-partition safeguard
pending validation. Report protein/pocket and ligand coverage separately
during feasibility review. A chain of alternating links can put dissimilar
endpoints in the same component even when every intermediate link is valid.
The measured concentration reflects that graph property. Biological
redundancy of all endpoints is unproven.

Before changing the rule, review the pairs that would actually be separated.
Start with the 254 pairs exposed by the smallest tested increase in the
pocket cutoff alone. Check for direct pocket evidence and curated family
relationships. A shared release component alone cannot resolve either.
Log any decision before outcomes are available, then rerun the full overlap
audit. Do not use a new group count as an independent sample size or adjust
cutoffs to fill the pilot quota.

Eight focused tests and the targeted regression suite passed (633 tests
including the focused tests, three integration tests deselected). The
separate Boltz run passed 24 with two skipped. Ruff passed. The pairs
and rule-comparison tables reproduced byte for byte after adding the
individual label and cutoff diagnostics.

## Step 4 · Identify the cases affected by raising pocket 50 to 70

The [review table](pocket-group-boundary.csv) contains 254 unordered
primary pairs involving 166 systems. Each pair shares a pocket 50 label
and ends up in different groups at pocket 70 after keeping the other
fields, intermediate records and explicit edges. The system IDs join to
the [current queue](pocket-unified-queue.csv). Alternative group IDs
are diagnostic labels only.

These pairs span eight pocket 50 labels and 12 distinct pairs of
alternative groups. Three labels account for 244 of the 254 pairs.
Start with `c1` (191), then `c11` (31) and `c2` (22). Reuse source
checks per unique system while retaining pair-specific decisions. This
table only covers pairs of primary records with a shared label. It omits
links through non-primary records, which also require validation before
any split change. No pair was adjudicated here.

```sh
python -m benchmarks.pocket_group_audit captures/pilot13 --report boundary > boundary.csv
cmp boundary.csv Process/pocket-group-boundary.csv
```

The extra test verifies that historical aliases resolve to current IDs
and an alternate path through a non-primary row keeps a pair out of the
table. Final regression results were 634 passed and three deselected.
The separate Boltz run passed 24 with two skipped. Ruff passed.
All five CSV outputs reproduced byte for byte in the final replay.
