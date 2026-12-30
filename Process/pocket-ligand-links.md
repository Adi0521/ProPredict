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
