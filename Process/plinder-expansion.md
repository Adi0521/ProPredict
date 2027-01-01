# Additional single-taxon review · Issue #13

## Step 1 · Verify the expansion queue and retrieve its inputs

December 31, 2026. Apply the [revised metadata screen](pocket-review-policy.md)
to the frozen [PLINDER 2026-09 release](plinder-review.md). Use only direct
source-review rows with one positive source taxonomy ID other than 9606.
Taxonomy is a metadata stratum. It does not verify the source organism or
the construct. Keep the existing exclusions for the other named collections
and all manual holds. The [loader](../benchmarks/plinder_expansion.py)
rejects repeated system IDs, conflicting versions and overlap with the
original PLINDER queue by system or accession.

The 2,156 systems cover 1,940 deposits. Of these, 1,820 contribute a
single system and 120 contribute more than one. A shared file or a repeat
instance does not establish independent evidence.

The local folder is `captures/pilot13/other-single/`. Keep it separate
from the historical files. The input identifiers are reproducible offline.

```sh
python -m benchmarks.plinder_expansion captures/pilot13 --queue > queue.csv
```

For accession `abcd` and pinned revision `M-m`, use the exact
[versioned wwPDB archive](https://files-versioned.wwpdb.org/pdb_versioned/data/entries/)
path `bc/pdb_0000abcd/pdb_0000abcd_xyz_vM-m.cif.gz` and save the basename
in `plinder-deposits/`. The archive supplied 1,930 exact revisions. For
22HH, 6U6A, 7EZL, 7JIW, 8FI4, 8FI6, 8U2R, 8U2T, 9IFZ and 9WGO the
directory listed a later minor revision only. Retain those ten systems
as unresolved without substituting newer coordinates.

Use the 723 distinct middle-character pairs to select `bc.parquet` from
the [PLINDER ligand archives](https://cameo3d.org/plinder/PLINDER-2026-09/ligand_archives/)
under `shards/`. The extraction requires a unique match on accession
and asymmetric ligand chain. All 2,016 distinct SDFs were recovered.

```sh
python -m benchmarks.plinder_expansion captures/pilot13 --extract
```

SHA-256 checksums follow the [earlier directory convention](plinder-review.md).
The queue hash covers the CSV bytes.

```text
7526b44f5440fe693830f8204359c3b35dca78e752b41ded93b3c23b4f205e02  queue.csv
90cb3324b9d68a83576154e7e1c5f9b17969e95851d616213d9a86f567674507  plinder-deposits/*.cif.gz
37c85900c2ef410038fd90771b37b05ea92fa5ff7a29a83ab02e0abe602f0e09  shards/*.parquet
0f56bf81580bf55c4340997536c03b9af5315c775cef0b7352c08f8a236d23da  plinder-sdf/*.sdf
```

## Step 2 · Review every source and check primary records

The [source ledger](plinder-expansion-review.csv) uses the same exact
revision, assembly, ligand identity, occupancy, position and quality rules
as the [original review](plinder-review.md) with the [pinned revision
amendment](pocket-review-policy.md). A second replay with five workers
reproduced the four-worker ledger byte for byte. A source tier never
certifies an independent reference.

| Source tier | Systems | Distinct accessions within tier | Median declared length | Above 263 residues |
|---|---:|---:|---:|---:|
| Primary review | 386 | 379 | 299 | 235 |
| Sensitivity review | 1,292 | 1,252 | 330 | 887 |
| Unresolved | 478 | 357 | 411.5 | 407 |

An accession can contribute to several tiers. Among unresolved rows, 146
flag a nonstandard residue, 142 fail component correspondence, 136 stop at
assembly operations and 54 lack a complete backbone. Reasons overlap.
All 142 component failures have hyphenated PLINDER component codes. Keep
these unresolved until correspondence can be checked explicitly. The
earlier 67-record assembly outcome cannot be assumed for these 136.

The [follow-up checks](plinder-expansion-checks.csv) cover all 386
primary records. The ordered position map matched every deposited chain.
Of these records, 119 have full observed coverage. Of the other 267, 233
lack at least one position inside an alignment, 28 have documented tags
or cloning artifacts only and six have an unclassified remainder.

The component rules route 75 records to standard review, 244 to component
scope review, 48 to unknown role, 13 to other ligand review and one to
possible additive review. Five have ambiguous companion identities. Their
component fields remain unassessed. The terminal checks run independently.

Of 32 primary records with no source notes, 15 still require component
scope review. **17** have no notes and a standard component route. Another
**five** have standard components and only documented terminal tags or
cloning artifacts missing. Keep these two sets separate. Neither route
establishes eligibility or permits trimming. No processed receptors were
generated. The pilot, scoring rules and earlier ledgers remain unchanged.

```sh
python -m benchmarks.plinder_expansion captures/pilot13 --workers 4 > expansion.csv
cmp expansion.csv Process/plinder-expansion-review.csv
python -m benchmarks.plinder_expansion_checks captures/pilot13 --workers 3 > checks.csv
cmp checks.csv Process/plinder-expansion-checks.csv
```

## Step 3 · Count groups before proposing a pilot roster

The [overlap replay](plinder-expansion-overlap.csv) uses the corrected
PLINDER source tiers, the [prior review labels](pocket-overlap-labels.csv)
and the [FoldBench and Astex comparison](astex-review.md). Keep all 2,156
[new labels](plinder-expansion-labels.csv) in the grouping graph, including
sensitivity and unresolved records. In the matched scope include the 27
reviewed FoldBench and nine reviewed Astex records. The broad scope uses
all 140 and 19 respective labels, including screened-out links.

Apply the [previous ligand decisions](pocket-ligand-second-review.md)
unchanged. The review-based policies conservatively retain the 222 new
cross-group record pairs in the existing 50 to 70 similarity band. They
have no new expert adjudication. Full-release label policies use only
their corresponding published grouping fields. Both earlier benchmark
reports replayed byte for byte after sharing the group membership code.

| Groups containing primary reviews | Before, matched | Before, broad | After, both scopes |
|---|---:|---:|---:|
| Release ligand cutoff 70 | 22 | 22 | 39 |
| Second review | 19 | 18 | 26 |
| Reconciled | 18 | 17 | 26 |
| Keep links flagged by either reviewer | 17 | 16 | 26 |
| Full release ligand components at 50 | 11 | 11 | 17 |

**The additional systems improve diversity, with strong concentration.**
Across 609 primary-review records, the conservative reviewer policy
leaves 13 groups containing prior primary records after all new links
are applied. Thirteen more groups contain expansion primary records only
among their primary members. Links through new rows merge some earlier
groups, so the net gains are nine in the matched scope and ten in the
broad scope. These counts are provisional. No partition has been assigned.

The [focused membership table](plinder-expansion-groups.csv) uses the
broad scope and the policy that keeps links flagged by either reviewer.
The 17 complete, standard, unflagged records span four groups. Adding
the five tag-only reviews brings that to five. Eighteen of the 22 share
one group. Three groups have no link to any prior row. These use the
same full graph as the main comparison, with no regrouping of the small
subset. The group name is the lexicographically smallest connected ID,
not a proposed representative. Under the full release cutoff of 50 the
22 span only two groups.

Use the [existing score graph](pocket-ligand-links.md) and release labels.

```sh
python -m benchmarks.plinder_expansion_overlap captures/pilot13 --labels > labels.csv
python -m benchmarks.plinder_expansion_overlap captures/pilot13 > overlap.csv
python -m benchmarks.plinder_expansion_overlap captures/pilot13 --groups > groups.csv
cmp labels.csv Process/plinder-expansion-labels.csv
cmp overlap.csv Process/plinder-expansion-overlap.csv
cmp groups.csv Process/plinder-expansion-groups.csv
```

The next curation pass should review representatives across groups before
considering additional members of a concentrated group. Verify the exact
construct, scope, assembly, ligand, local experimental support and processed
correspondence before enrollment. Keep the five tag-only cases separate
until boundary evidence is reviewed.
