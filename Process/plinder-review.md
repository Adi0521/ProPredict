# PLINDER source review · Issue #13

December 30, 2026. This is a retrospective workload estimate under the
[draft policy](pocket-review-policy.md). The pilot roster remains empty.

## Step 1 · Recover the systems behind the accession count

Apply the [source audit](pocket-source-audit.md) filters to the September
2026 PLINDER snapshot. Exclude the union of the full PoseBusters archive,
Astex and FoldBench by accession. Keep every qualifying system within an
entry, including repeat uses of a ligand. The loader checks that each
selected system occurs once and has a recorded source revision.

| Systems per accession | Accessions |
|---:|---:|
| 1 | 1,713 |
| 2 | 27 |
| 3 | 29 |
| 4 | 4 |
| 5 | 1 |

The result contains 1,875 systems from 1,774 accessions. Of those, 1,309
systems from 1,232 accessions have declared chain lengths above the
historical median of 263. These counts describe coverage before review.
No sequence, family or cross-partition independence is implied.
