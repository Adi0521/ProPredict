# Pair-level ligand series review · Issue #13

December 30, 2026. This retrospective check follows the
[ligand link audit](pocket-ligand-links.md). The question is which
specific links have evidence beyond PLINDER's fingerprint similarity.
No predictions or enrollment decisions enter the review.

## Step 1 · Recover the exact pairs

Use the same archived score files and the same starting groups with
pocket coverage at 50 and ligand similarity at 70. Keep all review tiers.
For each unordered pair of distinct score IDs with score at least 50 and
below 70, retain only record pairs in different starting groups. Assign
P01 through P24 in numeric order of the two score IDs. The identifiers
are local to this snapshot.

The [ledger](pocket-ligand-pairs.csv) contains 47 record pairs involving
53 distinct depositions. They represent 24 score ID pairs and 12 pairs
of starting groups. The group columns are canonical labels and can refer
to other records. The row columns identify the actual endpoints. One
score ID can occur in several records. Count each score ID pair once in
the evidence review.

Rebuild the ledger from the [pinned inputs](pocket-ligand-links.md)
with the bench extra installed.

```sh
python -m benchmarks.ligand_pair_ledger captures/pilot13/sources > pairs.csv
cmp pairs.csv Process/pocket-ligand-pairs.csv
```
