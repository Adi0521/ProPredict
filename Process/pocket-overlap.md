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

## Step 3 · How much independent coverage might remain?

**At the exploratory 50/50 cutoffs, the queue cannot supply 20 separate
groups with a primary review.** Of 37 groups across all records, only
12 include any of the 215 primary reviews. One contains 204 primary
reviews and the other 11 contain one each. Six groups have a primary
review longer than 263 residues. This large component is a consequence
of chaining shared labels. It does not mean all 204 systems are directly
similar or belong to a single biological family.

The PLINDER primary reviews occupy 11 groups. The four historical primary
reviews occupy two groups, one shared with PLINDER. Four of the 11 PLINDER
groups touch at least one historical record of any tier. Counting primary
rows alone would give 18 groups by losing links through other rows.
A separate graph traversal reproduced all baseline assignments. As an
additional diagnostic, masking only the release cluster labels for the
three historical major-version differences leaves 13 primary groups.

### What connects the records?

Across the two sources, either protein label alone yields 87 groups with
primary reviews. Using both gives 73. Adding accession and identical
ligand codes gives 52. From those 52, adding only pocket coverage at 50
leaves 27, while adding only fingerprint similarity at 50 leaves 20.
Including both leaves 12. Each count includes paths through all tiers.

The table shows groups with primary reviews when both types of similarity
are included. Protein and exact links stay fixed.

| Pocket coverage cutoff | Ligand 50 | Ligand 70 | Ligand 90 |
|---|---:|---:|---:|
| 50 | 12 | 22 | 27 |
| 70 | 13 | 27 | 36 |
| 90 | 15 | 32 | 40 |

Changing the ligand cutoff has the larger effect here. With the pocket
cutoff at 50, changing the ligand cutoff from 50 to 90 adds 15 groups.
With the ligand cutoff at 50, the same change to the pocket cutoff adds
three. Even at 70/70, 137 primary reviews remain connected in one group.
At 90/90 that largest group still contains 108.

### Decision and limits

Keep enrollment on hold. Higher cutoffs admit fewer links and can split
related systems across partitions. Choosing a cutoff solely to reach 20
would make the feasibility target determine the leakage rule. Review
the links that connect otherwise separate protein groups, starting with
ligand links that change between 50 and 70. Distinguish direct evidence
from indirect paths through the release before freezing the split rule.
The release labels alone do not identify every intervening pair. Rerun
grouping when additional reviewed sources or related-system metadata
become available. The 20-system operational pilot and the number of
independent groups should be reported separately.

Recreate the [full comparison table](pocket-overlap-counts.csv) from the
committed labels alone with `python -m benchmarks.review_overlap`.
The table counts groups with at least one relevant record. Largest group
size counts primary rows only. A singleton has one primary row and may
also have other rows. The primary-only comparison is a diagnostic and
does not implement the proposed split rule.
