# Reference reader review · Issue #13

## Step 1 · Isolate extra components in processed references

December 30, 2026. Of 219 records in primary review, 98 carry the
`extra_hetero` flag. The [historical queue](pocket-review-tiers.csv)
accounts for three, [Astex](astex-review.csv) for three and
[PLINDER](plinder-review.csv) for 92. The single [FoldBench](foldbench-review.csv)
primary record has no such flag. These are source records. Eligibility
and independence still require separate checks.

The [paired comparison](pocket-component-review.csv) covers **all seven**
primary records in the two collections with processed PoseBusters protein
and ligand files. The other collections use different source representations.
Their flags alone cannot establish a processed reader result.

| Processed reference | Strict reader | Diagnostic with distant components set aside |
|---|---|---|
| 7RUI_7QZ | Pass | Pass, no components set aside |
| 7U3J_L6U, 7XI7_4RI, 1S3V_TQD, 1V4S_MRK | Extra components | Pass, nine components across four files |
| 7RWO_7WN | Incomplete occupancy | Same rejection |
| 1XOZ_CIA | Insertion codes | Same rejection |

The offline diagnostic uses the archive's paired ligand and the existing
[inclusive 6 Å definition](pocket-scoring.md). It checks occupancy, alternate
locations and finite coordinates before considering any exclusion. A missing
protein pocket, a possible amino acid, an extra component without heavy atoms
or any extra heavy atom within 6 Å of a ligand heavy atom blocks the probe.
It retains the ordinary protein checks and returns only the inventory.
The nearest component set aside was 8.285 Å away in 7XI7_4RI.

In the CSV, an empty error field indicates a format pass. Each inventory
entry lists chain, component, author number with insertion code, heavy atom
count and minimum distance in Å, separated by colons. Distances are rounded
only for display. A failed probe sets nothing aside.

Distance alone cannot establish that a component is dispensable. Observed
sequences serve only as format controls. The [review policy](pocket-review-policy.md)
still requires independent verification of construct boundaries, component
roles and experimental support. No source bytes, scoring inputs, eligibility
decisions or pilot assignments changed. The strict replay reproduced the
63-row historical audit byte for byte and all nine Astex rejection reasons.

Reproduce with the [pinned archive](pocket-source-audit.md) and bench dependencies.

```sh
python -m benchmarks.component_review captures/pilot13/posebusters.zip > component-review.csv
cmp component-review.csv Process/pocket-component-review.csv
```

## Step 2 · Distinguish author numbering from missing residues

December 31, 2026. The [position review](pocket-reference-positions.csv)
covers every primary-review record flagged for a numbering break or insertion
under the [revised policy](pocket-review-policy.md). All 24 have a continuous
observed span in the deposited polymer scheme. Of these, 14 show both flags,
nine only a numbering break and one only insertions. The 6,195 observed
residues include 198 insertion codes. Nineteen records still lack terminal
positions and need construct review.

The [mapping check](../benchmarks/reference_positions.py) compares the
deposited chain, residue name, PDB residue number and insertion code at
each declared label position with the atom records. Each author key must
identify a single position. No sorting, renumbering or filling gaps is
allowed. Internal missing positions, zero-only positions, multiple models,
reordered residues and inconsistent identifiers all block the map.

For a curated protein file, `parse_mapped_reference` in the
[reader](../benchmarks/pocket_receptor.py) requires the corresponding
pinned mmCIF dictionary and an independently supplied sequence. It checks
every observed residue in order and retains the original residue IDs.
The caller must still verify deposit provenance, coordinate correspondence
and construct boundaries. The ordinary scoring and candidate paths are
unchanged.

The processed Astex 1XOZ file matches the entire deposited order. Its metal
connections still require [component review](pocket-component-roles.csv).
The other 23 records have no separate processed receptor in this audit.
The result resolves the numbering question only. No record was enrolled.

Reproduce using the [existing local sources](pocket-review-policy.md).

```sh
python -m benchmarks.reference_positions captures/pilot13 > positions.csv
cmp positions.csv Process/pocket-reference-positions.csv
```

## Step 3 · Locate alternate positions before deciding their impact

December 31, 2026. The [alternate review](pocket-reference-alternates.csv)
includes all 34 PLINDER sensitivity records whose only sensitivity reason
was an alternate location after the exact revision replay. No outcome or
candidate was inspected. Each record passed a fresh check of its revision,
sequence mapping, assembly, deposited ligand and paired SDF before review.

Across 491 heavy atom sites with 983 alternate positions, **none** is an
alignment backbone site or part of a pocket residue. The test includes
every observed heavy position in the residue. One atom at or inside 6 Å
from any ligand heavy atom is sufficient to include the entire residue.

| Disposition | Records | Evidence |
|---|---:|---|
| Distant sidechain review | 27 | 405 alternate sites with complete, consistent occupancy evidence |
| Retain sensitivity | 3 | Eight sites have a single alternate or occupancies that fail to sum to one |
| Retain sensitivity | 4 | 35 other partially occupied sites have no alternate recorded |

The [audit](../benchmarks/reference_alternates.py) requires at least two
distinct alternate labels per site, all positive occupancies and an
absolute difference from one below 0.0001, matching the [deposit comparison](pocket-deposits.md).
It checks that alternate sites on the same residue agree on labels and
occupancies. A mixture of blank and alternate labels on one site fails.
The seven retained records fall into disjoint categories in this snapshot.

The 27 are a separate review queue. Sixteen have extra components and
19 lack terminal positions, with overlap. Three carry neither flag.
All 27 remain in the sensitivity tier pending independent construct,
component and prepared-file review. No conformer was selected, no position
was averaged and no file was rewritten. Occupancy totals alone cannot
establish experimental certainty.

Reproduce with the same PLINDER 2026-09 snapshot and paired local files.

```sh
python -m benchmarks.reference_alternates captures/pilot13 > alternates.csv
cmp alternates.csv Process/pocket-reference-alternates.csv
```

## Step 4 · Check assemblies with multiple operations

December 31, 2026. The [assembly audit](pocket-reference-assemblies.csv)
resolved all 67 `assembly_operations` blocks in the [pinned review](pocket-review-policy.md).
They belong to 31 distinct deposits. PLINDER identifies one protein chain
per selected system, while the specified assembly generates several copies
of that chain. Using the identity operation alone would change the assembly.

| Copies in selected assembly | Deposits | System records |
|---:|---:|---:|
| 2 | 27 | 54 |
| 3 | 3 | 9 |
| 4 | 1 | 4 |

The [check](../benchmarks/reference_assemblies.py) requires one deposited
polymer chain, the exact revision, a matching protein and ligand instance,
and one generator listing both labels. For these explicit operation lists
it verifies the deposited oligomer count, distinct finite transforms,
orthogonality and a determinant of +1. The absolute numerical tolerance is
0.000001. Unsupported expressions and conflicting evidence stop the audit.
No coordinates are moved. This does not establish a biological preference
between the assemblies.

Each record maps to an existing author-defined monomer in the same deposit
with the same ligand label and component. Of those **31 distinct monomers**,
six were already in primary review, 17 in sensitivity and eight unresolved.
Keep the 67 assembly records as separate exclusions for the single-protein
profile. They add no new monomer or independent observation. Preserve their
IDs for split checks. The historical rejection ledger remains unchanged.

```sh
python -m benchmarks.reference_assemblies captures/pilot13 > assemblies.csv
cmp assemblies.csv Process/pocket-reference-assemblies.csv
```

## Step 5 · Check missing terminal positions against the deposited construct

December 31, 2026. The [terminal review](pocket-reference-termini.csv)
covers all 179 PLINDER primary candidates with missing ends, plus the six
other primary records with the same flag. In PLINDER, 41 are missing only
N-terminal positions, 25 only C-terminal positions and 113 both.

| First disposition | PLINDER | Other sources |
|---|---:|---:|
| Missing position inside a deposited reference alignment | 157 | 5 |
| All missing positions explicitly described as tags or cloning artifacts | 15 | 1 |
| Outside alignment with one remaining initiating methionine | 7 | 0 |

The [check](../benchmarks/reference_termini.py) compares the declared
polymer scheme to the entity sequence and the [verified position map](pocket-reference-positions.csv)
method. All 2,584 missing terminal positions across 185 records agree with
the unobserved-residue tables. An alignment span is a conservative reason
for review. It cannot by itself prove that every position has an equivalent
database residue or affects the pocket.

For tag-only review, each absent position must be outside all reported
alignments for the chain, match the declared residue and have one explicit
`expression tag` or `cloning artifact` annotation linked to a known
alignment, with no corresponding database residue reported. An initiating
methionine does not qualify. The unclassified initiator count is a subset
of unclassified positions. Even a documented tag was part of the experimental
construct. Approve no truncation on that evidence alone.

Eleven of the 15 PLINDER tag-only cases have the standard component route
and no review note beyond missing ends. All 11 share the same provisional
`joint_50` group as the 13 standard records with no review notes in the
[earlier overlap table](pocket-overlap-labels.csv). This comparison uses
the [original grouping convention](pocket-overlap.md). It does not
establish 24 independent observations or assign a split. No sequences
were trimmed and no source tier, scoring rule or pilot assignment changed.

```sh
python -m benchmarks.reference_termini captures/pilot13 > termini.csv
cmp termini.csv Process/pocket-reference-termini.csv
```
