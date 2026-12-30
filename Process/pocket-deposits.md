# Reference deposition review · Issue #13

## Step 1 · Check sequence coverage

The [63-record review queue](pocket-reference-audit.csv) is fixed. This
audit uses the deposited experimental models from the
[RCSB PDB archive](https://www.rcsb.org/docs/programmatic-access/file-download-services).
The [coverage check](../benchmarks/deposit_coverage.py) joins declared
polymer positions to observed heavy atoms through the deposited chain and
[sequence index](https://mmcif.wwpdb.org/dictionaries/mmcif_pdbx_v50.dic/Items/_atom_site.label_seq_id.html).
It separates unobserved positions inside the observed span from missing
termini. A position with only zero occupancy is recorded separately.

Of 26 processed records with numbering gaps, 23 also have internal positions
without deposited heavy atoms. Three have continuous internal coverage
despite breaks in the author numbering. Those three require a correspondence
review before assigning a missing-residue reason. Of all 63, 55 have missing
terminal positions. An exact comparison against the observed sequence alone
can therefore miss differences from the declared construct. None of these
counts establish whether an unobserved residue would be inside a pocket.

## Step 2 · Compare the processed files with the deposits

**Keep the review queue separate from the pilot.** The strict parser detects
a real loss of information in the processed representation, but its first
error cannot tell us whether a reference is scientifically usable. Retain
the original screen for reproducibility. Review alternate positions and
construct correspondence explicitly before proposing any new eligibility
rule. This audit changes no scoring rules or assignments.

The [comparison table](pocket-deposits.csv) has 63 rows for major version
1 and three additional version checks. Use only the 63 version 1 rows for
the following counts. A first **major** version may include later minor
updates. The reference source is the deposited model, with no independent
density review. These measurements cannot establish which alternate is
right or how many structures should be admitted.

### Why did the first screen stop?

The [processed-file audit](pocket-reference-audit.csv) counts the first
reason once per record. The occupancy group breaks down as follows.

| Evidence for the 54 first occupancy rejections | Records |
|---|---:|
| Every flagged protein heavy atom has multiple deposited positions with occupancies summing to one | 28 |
| Every flagged atom has multiple positions, but some totals differ from one | 1 |
| At least one zero-occupancy or single-position observation, with all flagged atoms matched | 22 |
| At least one ambiguous correspondence remains | 3 |

Overall, 49 of the 54 have at least one flagged atom with multiple
[deposited positions](https://mmcif.wwpdb.org/dictionaries/mmcif_pdbx_v50.dic/Items/_atom_site.label_alt_id.html).
The processed file audit found no protein alternate-location labels.
The 28 cases in the first row therefore warrant a review of how the
processed file represented the alternatives. Summed
[occupancy](https://mmcif.wwpdb.org/dictionaries/mmcif_pdbx_v50.dic/Items/_atom_site.occupancy.html)
does not make a single position certain. Of these 28, 26 also have
internal gaps, extra non-water hetero atoms or both.

The other first outcomes are five protein-only format rejections, two
unsupported polymer residues, one numbering gap and one reader pass.
All five extra-component files have corresponding non-water hetero atoms
in the deposits. Excluding every such file is a limitation of the current
profile. Their physical relevance still needs review. The numbering-only
rejection has continuous internal coverage, missing termini and a deposited
ligand alternate. The two unsupported polymer cases remain unresolved.

### Matching and provenance

The [comparison](../benchmarks/deposit_audit.py) matches retained heavy atoms
by author chain, residue number, insertion code, residue, atom name, element
and location within 0.002 Å per axis. The sole long author polymer chain
AAA in 7OEO maps to the processed A, with all 905 positions checked. The
processed PDB uses two decimals for occupancy. Allowing half a printed unit
accounts for 290 rounded values. Among 119,678 processed protein heavy atoms,
21 locations lack a unique position match. Occupancy separates four of those
ties. The remaining 17 are unresolved in three files. No coordinate was
rewritten. The five mutually exclusive atom counts are zero, no_alt,
single_alt, multiple_alt and unverified. The sum_one column is a subset
of multiple_alt, with an absolute tolerance of 0.0001.

The SDF check compares retained ligand elements and locations within the
same component ID. All 1,778 heavy atoms matched across major version 1.
Six records have partial ligand occupancy and two have ligand alternates,
with one overlap. A position match alone cannot verify chemical identity.
Blank ligand flags mean an incomplete match.

The additional major versions are 7BJ6, 7PL1 and 7RWO. The 7PL1 version
2 comparison failed to match all 27 archived ligand atoms and 1,568 of
1,629 protein positions. Version 1 matched all those positions. Counting
the version 2 discrepancy as a preprocessing error would misattribute it.

### Reproduction

Use the [PoseBusters input archive](https://zenodo.org/records/8278563)
and the local mmCIF files named in the table. The SHA-256 values cover the
decompressed mmCIF bytes. Public coordinates came from the
[RCSB download service](https://www.rcsb.org/docs/programmatic-access/file-download-services)
and earlier revisions from the wwPDB archives for
[7BJ6](https://files-versioned.wwpdb.org/pdb_versioned/data/entries/bj/pdb_00007bj6/),
[7PL1](https://files-versioned.wwpdb.org/pdb_versioned/data/entries/pl/pdb_00007pl1/)
and [7RWO](https://files-versioned.wwpdb.org/pdb_versioned/data/entries/rw/pdb_00007rwo/).
The comparison runs locally with the project's pocket extra.

```sh
python -m benchmarks.deposit_audit "$ARCHIVE" Process/pocket-reference-audit.csv "$DEPOSITS" > /tmp/deposit-review.csv
cmp Process/pocket-deposits.csv /tmp/deposit-review.csv
```
