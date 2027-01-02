# Reviewing the 45 priority c0 pairs · Issue #13

January 1, 2027. This is an offline, exploratory review of the
[original 20% trial](pocket-ligand-crossings.md#focused-review-and-verification).
The 45 pairs were selected because they are two steps apart at 50, still
connected at 65, or both. These are cross-pool pairs in one particular
allocation. No model outcomes, enrollment decisions or holdout data
entered the review.

## Step 1 · Resolve the actual depositions

[Replay the observed-link trial](../benchmarks/pocket_c0.py) and require
the regenerated focus file to match byte for byte. Assign C01–C45 in
the frozen focus order. Match both numeric score IDs, component codes,
trial pools and multiplicities. The [expanded ledger](pocket-c0-pairs.csv)
has 73 record comparisons. The [source table](pocket-c0-sources.csv)
contains 23 selected systems, 22 distinct PDB entries and 18 ligand
score nodes with 18 component codes. Two MAN instances share a deposit.
GSH and UB7 each occur in three systems. Assess the relationship once
per distinct score-node pair.

Verify each compressed deposit hash, accession, exact major and minor
revision, chain and component ID before reading the archived component
name, type, structure title and first citation DOI. Eighteen of the 22
entries have a first DOI, with 17 distinct values. No comparison has
the same recorded DOI on both sides. A missing or different citation
cannot rule out a shared series. The titles and names are metadata
from the pinned [source snapshot](pocket-unified-screen.md), independent
of the similarity paths but subject to the original annotations.

Use the same bench and pocket environment and capture layout.

```sh
export PYTHONPATH=.venv/pocket-deps
python -m benchmarks.pocket_c0 captures/pilot13 --output captures/pilot13/unified/c0
for report in pairs sources
do
  cmp "captures/pilot13/unified/c0/pocket-c0-$report.csv" "Process/pocket-c0-$report.csv"
done
```
