# Review overlap · Issue #13

December 30, 2026. This is a descriptive feasibility check. No split,
eligibility rule, model threshold or roster changes here.

## Step 1 · Define the comparison before counting groups

Use all 1,875 [PLINDER review systems](plinder-review.csv) and all 63
[historical records](pocket-review-tiers.csv). Count the 211 PLINDER
primary reviews separately from the four historical primary reviews, then
together. Neither tier guarantees eligibility. Other benchmark rosters
were used to exclude duplicate accessions during source screening. They
have no reviewed rows beyond this scope.

Apply the [pilot grouping rule](pocket-pilot.md) to the full review
queue before counting any subset. Sharing any one label in the same
column links two rows. Keep transitive links through sensitivity and
unresolved rows. A blank contributes no evidence in either direction.
The [component helper](../benchmarks/review_groups.py) uses the smallest
row ID as a reproducible group name. This is a label only, with no
preference for that row as a representative.

Use these provisional comparisons based on the September 2026
[PLINDER release](https://cameo3d.org/plinder/PLINDER-2026-09/) and
[cluster definitions](https://plinder-org.github.io/plinder/dataset.html).

- Treat shared PDB accessions and identical ligand component codes as
  links. Use both sequence and structure representative pairs (entry
  and chain) as complementary proxies for protein family.
- Use reciprocal components for pocket coverage (`pocket_qcov`) and
  ligand similarity (`tanimoto_similarity_ecfp4_1024`). Each component
  can connect indirectly through the release graph. Its members need
  not all meet the pairwise cutoff. A pocket coverage link measures
  overlap of mapped positions. A fingerprint link approximates chemical
  relatedness. Neither supplies a curated family or series definition.
- Use 50 for both as a broad initial comparison. Compare 70 and 90
  to measure dependence on the cutoff. Vary one dimension at a time
  as well as both together. Use the same protein and exact links in
  each comparison. These are exploratory release cutoffs, chosen before
  counting groups. No random sampling or outcome-based tuning is used.

Report missing assignments separately. Counts with the observed links
are ceilings on the group count if further links are added. They cannot
establish independence, novelty relative to training, or available sample
size after reference review.

## Step 2 · Match the two ledgers to the release

The [label ledger](pocket-overlap-labels.csv) retains all 1,938 review
rows from 1,837 distinct accessions. Both protein tables supplied one
chain per accession. The representative entry and chain form the label
in each protein column. These are release assignments. No identity cutoff
was inferred from them.

The 1,875 PLINDER systems matched by system ID. For historical rows,
require a unique annotation with the same accession and ligand component
code. Assemble the ligand ID from the entry, biological assembly, ligand
instance and asymmetric chain, including when a system has several
ligands. In total 1,937 distinct ligand IDs have all six component labels.
The remaining historical sensitivity record, 7WPW_F15, keeps its protein
and exact labels. Its ligand ID and all six component labels are blank.
All 215 primary reviews have all labels.

Three historical records have a different major version in the release,
including one primary review. Retain the release links as provisional
evidence and preserve both version numbers. The [source audit](pocket-source-audit.md)
also found a length discrepancy for one of those three. The ledger uses
the original reviewed length. No historical reference was replaced.

### Reproduction

Use the [review snapshot](plinder-review.md) with the `bench` extra.
Put the [chain cluster files](https://cameo3d.org/plinder/PLINDER-2026-09/protein_clusters/)
and [ligand cluster table](https://cameo3d.org/plinder/PLINDER-2026-09/index/)
in the same local sources directory. Their SHA-256 values are below.

```text
c9eaa060e0479af7f1f403c6b5b335a60542abbd143c7005c9538f0d1c67b573  sequence.parquet
c3a39174c2de14121b1fa13091a91b4bc6c0ddd9b17e858a21cadc8aa7b34a31  structure.parquet
196af6743fb9fce9abf2adab3fb98cd0035593bb51f59e83bf283dad52c71289  ligand_clusters.parquet
```

```sh
python -m benchmarks.plinder_overlap captures/pilot13/sources > labels.csv
cmp labels.csv Process/pocket-overlap-labels.csv
```

The `joint_50` column records the initial comparison with both cutoffs
at 50. Component IDs in different columns are unrelated even when their
printed labels coincide.
