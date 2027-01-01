# Ligand links across review groups · Issue #13

December 30, 2026. This follows the [overlap comparison](pocket-overlap.md).
It examines how the published release groups affect a retrospective count.
No reference, enrollment rule, partition or prediction changes here.

## Step 1 · Which components explain the change from 22 groups to 12?

Keep all 1,938 review rows. Link shared accessions, identical component
codes, protein sequence or structure representatives, and pocket coverage
components at 50. Hold those links fixed. Start with ligand components at
70. Count a group once if it contains any of the 215 primary reviews.

For each ligand component at 50 that spans multiple starting groups,
calculate two changes. First add it alone to the starting graph. Then
remove it alone from the graph with all the 50 links, retaining the 70
links in both cases. These checks distinguish redundant connections from
ones that change the count on their own. Effects can overlap in general.
All labels here refer to the September 2026 PLINDER release.

| Ligand component at 50 | Review rows | Starting groups touched | Of those, with primary reviews | Primary groups lost when added alone | Primary groups recovered when removed alone |
|---|---:|---:|---:|---:|---:|
| c0 | 676 | 33 | 10 | 9 | 9 |
| c206 | 2 | 2 | 2 | 1 | 1 |
| c34 | 3 | 2 | 1 | 0 | 0 |
| c37 | 7 | 2 | 1 | 0 | 0 |
| c44 | 4 | 2 | 1 | 0 | 0 |

Only these five of 790 nonempty labels join distinct starting groups.
The 676 rows in c0 span 148 protein groups, defined by shared sequence
or structure representatives. They include 53 primary reviews, 459
sensitivity reviews and 164 unresolved records. The ten starting groups
they touch with primary reviews contain 203 primary reviews in total.
Connections through other rows explain why the effect extends beyond
the 53 primary members of c0. The two c206 members are a primary review
and a sensitivity review. The latter already belongs to a group with
a primary review.

Reproduce the [component effects](pocket-ligand-components.csv) from
the [committed labels](pocket-overlap-labels.csv) with
`python -m benchmarks.review_bridges`.

## Step 2 · How much comes from direct similarity?

**Five of the ten lost groups can be explained by direct matches within
the review queue. The remaining five require paths through outside
ligand IDs in this comparison.** Here a direct match means a published
pair score at or above the cutoff. A path may include several such pairs.
Direct matches can themselves form chains.

| Ligand links included, in order | Groups containing primary reviews | Change |
|---|---:|---:|
| All release links at 70 | 22 | Starting point |
| Also add direct scores from 50 inclusive to 70 exclusive between reviewed ligand IDs | 17 | −5 |
| Also allow paths through the remaining release IDs at 50 | 12 | −5 |

This decomposition keeps the full release links at 70 throughout. As
a separate check, restricting **all** ligand paths to the reviewed IDs
gives 25 groups at 70 and 17 at 50. The protein, accession, component
code and pocket rules stay fixed in every comparison. The pocket labels
can still include indirect links through the release.

The largest ligand component at 50, c0, contains 35,636 of the release's
63,568 ligand score IDs. Only 510 of those 35,636 IDs appear in this
review. Its reach makes it important to distinguish shared membership
from a direct link between reviewed records.

### What would a switch to 70 leave separated?

These are unordered direct pairs with scores in the interval [50, 70).
One ligand score ID can occur in multiple review records. In the last
row, a pair connects two groups that are separate under the full release
rule at 70 with pocket coverage at 50.

| Direct links | Record pairs | Distinct ligand ID pairs |
|---|---:|---:|
| All reviewed pairs in the interval | 2,082 | 830 |
| Between different protein groups | 1,289 | 184 |
| Between different starting groups | 47 | 24 |

The 47 record pairs span 12 pairs of starting groups. Of those records
paired across groups, 45 pairs belong to c0, one to c206 and one to c37.
Eleven pairs contain one primary review and 36 contain none. A search
restricted to pairs of primary reviews would miss all 47. They are
possible links across future splits, with no split assigned yet.

### Verification and reproduction

The [offline audit](../benchmarks/ligand_link_audit.py) joins the
[annotation table](https://cameo3d.org/plinder/PLINDER-2026-09/index/)
by ligand instance ID and uses the numeric `ligand_smiles_id` to look up
[published score pairs](https://cameo3d.org/plinder/PLINDER-2026-09/ligand_scores/).
The [PLINDER score definitions](https://plinder-org.github.io/plinder/dataset.html)
describe the retained ECFP4 Tanimoto scores. The audit reads the numbers
as supplied, requires matching reciprocal scores at or above 50 and
excludes self-pairs. It uses no molecular coordinates.

All 1,937 annotated rows mapped to 1,668 distinct score IDs. The one
missing historical annotation retains its other links. Recomputed
components matched the published ligand labels on every mapped review
record at both cutoffs, allowing for arbitrary component names.

Place both September 2026 release files in the local sources directory.
Their SHA-256 values are below.

```text
4ec9dab08badd387df032d5f83ecb55c7e33b59bf49f513a2e409c497eb752d6  annotation_table.parquet
6ac79d9f86cebd346fc4af478aa138d218fab25fab3b4bad11d71ff0396f2008  retained.parquet
```

Reproduce the [pair and group counts](pocket-ligand-counts.csv) with the
`bench` extra from the repository root.

```sh
python -m benchmarks.ligand_link_audit captures/pilot13/sources > counts.csv
cmp counts.csv Process/pocket-ligand-counts.csv
```

### Recommendation

Keep 50 as a conservative sensitivity check. Neither cutoff has been
validated as a ligand-series definition. Moving to 70 purely to clear
the 20-group target would leave 24 direct ligand ID pairs in separate
groups. Dropping all outside ligand paths at 50 still leaves a shortfall
of three groups before eligibility review.

Before freezing a rule, review those 24 distinct pairs for shared series
using independent source annotations. Keep the review blind to model
outcomes, log uncertain calls and rerun grouping across all rows. A
20-system operational pilot can still test pipeline behavior with fewer
than 20 groups if the report distinguishes the two counts.
