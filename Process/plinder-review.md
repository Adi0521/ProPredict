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

## Step 2 · Check the evidence available at the source

[PLINDER describes receptor reconstruction](https://plinder-org.github.io/plinder/dataset.html#structures-and-reconstruction)
from a versioned deposit. This audit has no independent processed receptor
for comparison. Consequently `source_tier` describes **only the source
checks**. The processed reader result, receptor and extra-component
correspondence, and any changes introduced during preparation remain unknown
for every system. A primary review here cannot be counted as a pass under
the full draft policy.

- Join the selected systems one to one to PLINDER's annotation identities.
  Require a single protein instance and check the assembly and ligand labels.
  Keep the 1,805 distinct asymmetric-unit ligand files associated with all
  1,875 systems. A shared file supplies no additional independent evidence.
- Use the [wwPDB versioned archive](https://www.rcsb.org/docs/programmatic-access/file-download-services)
  and check the accession and both revision numbers in each available file.
  The archive supplied 1,760 of 1,774 exact revisions. The other 14 indexes
  listed different revisions. Leave those rows unresolved. Also retain the
  48 systems from 47 entries with a later major revision as unresolved under
  the historical first-major convention.
- For the remaining rows, require a single model, agreement with the declared
  length and one shared assembly operation. Leave more complex operations
  unresolved. Compare ligand heavy atoms by component, element and position
  within 0.002 Å per axis in the original frame. Ties cannot establish a
  unique match. No coordinates are fitted or rewritten.
- Reuse the [coverage rules](../benchmarks/deposit_coverage.py) and 6 Å
  reference pocket. Apply the draft precedence to observable flags. Count
  **any deposited protein alternate** as a sensitivity flag here, a
  conservative choice because a processed file could omit the alternate.
  Consider heavy atoms only. Early failures record the first unsupported
  check. Subsequent blank fields in those rows mean unevaluated. Where
  evidence is available, retain overlapping reasons across categories.

### Reproduce the offline review

With the `bench` and `pocket` extras, run from the repository root.

```sh
python -m benchmarks.plinder_review captures/pilot13 --workers 4 > captures/pilot13/plinder-reviewed.csv
```

The local snapshot contains `posebusters.zip` and the [source audit
files](pocket-source-audit.md) in `sources/`, with the FoldBench roster
named `foldbench.csv`. In the same folder, `annotation_identity.parquet` is
a projection of the release annotation table onto the six columns listed
in [load_records](../benchmarks/plinder_review.py). The two other folders
contain the original files under the following naming conventions.

- `plinder-deposits/pdb_0000{accession}_xyz_v{major}-{minor}.cif.gz`
- `plinder-sdf/{accession}_{ligand_asym_id}.sdf` from the
  [release ligand archives](https://cameo3d.org/plinder/PLINDER-2026-09/ligand_archives/)

SHA-256 values for the additional inputs follow. The directory hash is
taken over lines of lowercase SHA-256, two spaces, basename and LF in
basename order. Include only the indicated files.

```text
1b7896815cbb708a01c53afa432d868baa4fe54b63fff484bdd287eb21cfaba1  annotation_identity.parquet
a5829eabeeecb42fe3f31e46c8b02dec830d3f7799b1c021acbbf3a4962ce770  plinder-deposits/*.cif.gz
59fdb871eaeafa3c060a210f4a3456f4d175d595b0d188f1e4d4561060bd6d78  plinder-sdf/*.sdf
```

## Step 3 · Assess coverage and review workload

**PLINDER broadens the range of lengths available for review. Whether 20
independent systems will qualify remains open.** The [system ledger](plinder-review.csv)
includes every system and all observed reasons. A second run reading the
archived files directly reproduced all fields for all 1,875 systems.

The table counts systems except in the accessions column. The cutoffs
are the historical queue medians. Length is in residues and ligand size
is the number of heavy atoms. The last row measures workload only.

| Source review | Systems | Accessions | Median length | Above 263 | Median ligand size | Above 28 |
|---|---:|---:|---:|---:|---:|---:|
| All | 1,875 | 1,774 | 299 | 1,309 | 26 | 705 |
| Primary | 211 | 209 | 263 | 103 | 27 | 74 |
| Sensitivity | 1,281 | 1,254 | 303 | 882 | 26 | 483 |
| Unresolved | 383 | 334 | 314 | 324 | 26 | 148 |
| Primary and sensitivity combined | 1,492 | 1,463 | 298 | 985 | 26 | 557 |

Twenty-three accessions occur in two tiers. Count each accession once
within each row. The four historical primary reviews ranged from 127 to
187 residues. Here the range is 96 to 624, with 103 systems from 101
accessions above 263. Longer systems account for 48.8% of primary reviews
and 69.8% of all systems. The screen still changes the length distribution.
The different source filters and the absence of a processed receptor
comparison prevent a like-for-like comparison of pass rates.

### What needs review

Reasons overlap within each group.

- **Primary.** Of 211 systems, 198 carry follow-up notes. Missing terminal
  positions occur in 175, other non-water components in 92, numbering
  breaks in 22, partial occupancy on distant sidechains in 15 and insertion
  codes in 14. Only 13 have no such notes, including five longer than 263.
  Restricting review to those 13 alone would leave a shortfall of at least
  seven even if every one qualified independently.
- **Sensitivity.** The most frequent flags are protein alternate positions
  (803), internal gaps (780) and partial backbone occupancy (735). There
  are 118 with partial pocket occupancy, 90 with partial ligand occupancy,
  63 with other components near the pocket, 55 with zero-occupancy protein
  atoms and three with ligand alternates.
- **Unresolved.** Unsupported residues affect 154 systems and incomplete
  backbones affect 100. The other blockers are assembly operations (67),
  later major revisions (48), missing revisions (14), positions observed
  only at zero occupancy (13) and component correspondence (6).

### Decision

Retain the existing quality requirements. The next review should establish
related-system groups across all sources and partitions before counting
independent coverage. Review construct boundaries, assembly, ligand
identity, local experimental support and processed-file correspondence
before any enrollment. Keep the 198 flagged primary reviews visible to
avoid silently selecting only the easiest cases. No reader, threshold,
split, prediction or enrollment changed in this assessment.
