# Which reference sources should the pilot use?

December 29, 2026 · [Issue #13](https://github.com/Adi0521/ProPredict/issues/13) · [Exact search queries and methods](pocket-source-audit.md) · [Coverage CSV](pocket-source-coverage.csv)

**Choose PLINDER 2026-09 as the next source to review.** Keep the PDB as
the authority for deposited evidence and use FoldBench as a second roster
for comparison. Retain the historical PoseBusters analysis with a version
label. None of these collections establishes pilot eligibility on its own.

The [historical screen](pocket-review-policy.md) gave four primary-review
records. Their declared protein lengths ranged from 127 to 187 residues,
all below the queue median of 263. The immediate question is whether a
broader collection includes longer proteins and enough information to
investigate measurement uncertainty.

## What the file checks showed

Counts below are **distinct PDB accessions**. The order credits the named
benchmarks before PLINDER. The broad metadata screen covers human monomeric
X-ray entries with a single protein chain and resolution at most 2.5 Å.
The next column adds PLINDER's system flags for one protein chain, one
proper ligand chain, no reported covalent ligand and a passing source
validation flag. The final column counts longer entries within that subset.

| Source after removing shared accessions | Accessions | Broad screen | Plus PLINDER flags | Of those, above 263 residues |
|---|---:|---:|---:|---:|
| PoseBusters archive, historical baseline | 428 | 77 | 15 | 11 |
| Astex Diverse | 85 | 19 | 9 | 5 |
| FoldBench outside the historical archive | 527 | 140 | 30 | 11 |
| PLINDER outside all three rosters | 140,742 | 11,253 | 1,774 | 1,232 |

**What this supports.** PLINDER provides the broadest additional coverage
of the length range missing from primary review. The 1,232 longer entries
are 69.4% of its 1,774 additional entries with the specified flags.
No estimate of how many will clear independent review follows from this
screen. It counts an accession if any annotated system qualifies. Ligand
identity across datasets, local density, construct fidelity, assembly,
related families and cross-split independence remain unverified.

**A correction to the baseline.** The [PoseBusters authors](https://github.com/maabuu/posebusters/issues/26)
explain that the final benchmark added a crystal-contact exclusion during
peer review. The 308 final codes are a subset of the 428 files we used.
Only **41 of 63** historical review records and **2 of 4** primary-review
records appear on the [final list](https://github.com/maabuu/posebusters/issues/16).
Report the original queue as archive-derived. Keep final-set membership
separate from the project's eligibility decision. Recheck the discrepancy
before citing the four as evidence of benchmark coverage.

## Search terms and source decisions

I searched in three directions. The [search log](pocket-source-audit.md)
lists all nine queries verbatim, the release files, checksums and counting
rules. A dataset name in a search result alone was insufficient to recommend it.

| Search focus | Keywords used | Decision criterion |
|---|---|---|
| Versioned collections | PLINDER, FoldBench, release, index, metadata, clusters | Can we identify a fixed release, compare membership and trace overlap? |
| Independent quality evidence | X-ray, electron density, curated, validation reports, Iridium | Can we distinguish an experimental observation from a prepared structure? |
| Alternative collections | Binding MOAD, PDBbind, HiQBind, Astex Diverse, download, registration | Does the source add accessible evidence for this study? |

### Collections checked against actual files

| Source | Decision | Reason and tradeoff |
|---|---|---|
| [PLINDER 2026-09](https://plinder-org.github.io/plinder/dataset.html) | First choice for review | Broadest additional pool. Release tables include revision, validation and grouping metadata. The index and validation files agree on 611,929 system IDs, one fewer than the [release overview](https://github.com/plinder-org/plinder). Use the measured count and preserve the discrepancy. |
| [RCSB PDB and wwPDB](https://www.rcsb.org/docs/programmatic-access/file-download-services) | Retain for verification | The [earlier audit](pocket-deposits.md) checked all 63 deposits and three older versions. One length differs between our historical and newer metadata. Pin exact revisions before comparisons. |
| [FoldBench](https://github.com/BEAM-Labs/FoldBench/blob/97ce797e7ad8bd44835392d6f0b4fea5557453b6/targets/interface_protein_ligand.csv) | Secondary roster | Its 558 interfaces reduce to 554 PDB entries. Of those, 27 overlap the archive and 542 occur in PLINDER. Its [homology cutoff](https://github.com/BEAM-Labs/FoldBench) cannot establish novelty for our model. |
| [PoseBusters](https://zenodo.org/records/8278563) | Keep as historical control | The existing audit is reproducible. The final 308 do not expand the 428. Retain both denominators explicitly. |
| [Astex Diverse](https://zenodo.org/records/8278563) | Reserve for cross-checks | All 85 accessions are outside the archive's PoseBusters subset and FoldBench. All 85 also occur in PLINDER. It adds a historical comparison with limited additional breadth. |

### Collections reviewed through documentation only

| Source | Decision for this round | Why |
|---|---|---|
| [Iridium](https://www.eyesopen.com/iridium-database) | Keep as a quality comparator | The curators investigated density and ligand identity and describe 121 high-trust structures. Re-refinement changes the provenance of coordinates. No overlap or eligibility count was verified here. |
| [HiQBind](https://github.com/THGLab/HiQBind) | Defer prepared coordinates | Its purpose includes correcting structures. That could obscure the missing observations and ambiguity this audit measures. Its curation notes may still be useful. |
| [Binding MOAD](https://doi.org/10.1038/s41598-023-29996-w) | Defer | The authors describe a final data update. I did not verify a stable downloadable release for this comparison. Its affinity annotations are secondary to the current question. |
| [PDBbind+ refined 2025](https://www.pdbbind-plus.org.cn/announcements/pdbbind-2025-refined-set) | Drop the paid package from this round | The publisher describes subscriber access to the prepared expanded package. A paid dependency is unnecessary for the current public-source comparison. Older editions were not assessed. |

## Decision boundary

Use the additional metadata to assess whether a wider review is worthwhile.
Keep original and prepared evidence distinguishable, report screening losses,
and verify family, pocket and ligand-series overlap before claiming independent
coverage. The count of 20 remains a feasibility target. This report changes
no roster, protocol, threshold or locked partition. No new predictions were run.
