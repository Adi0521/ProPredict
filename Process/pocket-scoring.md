# Offline pocket scoring for Issue #13

## Step 1 · Coordinate errors in a common frame

The [study plan](../research_plan/pocket-reliability/ProPredict_Pocket_Reliability_Research_Plan.md)
and [audit](../research_plan/pocket-reliability/ProPredict_Branch_and_Study_Audit.md)
require a receptor fit before measuring the ligand. The pilot uses one
least-squares fit on the matched N, CA, C and O atoms of the entire receptor,
with equal atom weights and a proper rotation. Apply that transform to the
saved ligand and the pocket backbone. Measure the smallest ligand error over
chemically equivalent atom orderings. Fitting the ligand separately would
hide a displacement relative to the protein.

[Geometry tests](../tests/test_pocket_geometry.py) use fixed coordinates.
All distances are in angstroms. The pilot thresholds are provisional.

## Step 2 · Match the observed receptor

[The reader](../benchmarks/pocket_receptor.py) requires one model and one
standard protein chain with an exact, contiguous observed sequence. The
reference and candidate can use different chain names and numbering offsets.
Unresolved alternates, insertion codes, partial occupancies, extra chains,
cofactors and missing backbone atoms are unsupported. The candidate needs
one ligand on its own chain. Water is ignored. Use a curated receptor file
without the reference ligand and a separate SDF. Validate omitted residues
against the original construct during curation.

The 14 reader tests cover the stored mmCIF and a derived PDB, including a
terminal END record encountered in the public archive.

A local format check on the 63 preliminary human monomer records from
[PoseBusters archive 8278563](https://zenodo.org/records/8278563) used
each file's own observed sequence as a parser control. One passed. First
rejection reasons were partial occupancy (54), additional hetero residues
(5), unsupported polymer residues (2) and a numbering gap (1). This strict
whole-chain check cannot establish reference eligibility. Review source
conformers, constructs and pocket completeness independently before
enrollment. No systems have been enrolled or predicted.

## Step 3 · Verify the ligand correspondence

Install the separate offline dependencies with `python -m pip install -e '.[pocket]'`.
[The ligand reader](../benchmarks/pocket_ligand.py) checks a single 3-D
SDF against the requested SMILES. For a saved complex with no ligand bond
table it checks heavy elements and inferred connectivity. The reference
supplies bond orders and charges under that assumption. The coordinates
supply the observed stereochemistry. This cannot independently establish
protonation or bond order.

The evaluator accepts only correspondences equivalent under the reference
molecule's stereochemistry-aware graph symmetries. It leaves an ambiguous
bond assignment or more than 4,096 matches unresolved. Five tests cover
reordering, symmetry, mirrored coordinates and bad or conflicting inputs.

## Step 4 · Score and rejoin a saved capture

[The offline scorer](../benchmarks/pocket_scoring.py) has no runtime entry
point. Supply the original system ID, the curated reference receptor and
one matching ligand SDF in the same experimental coordinate frame. The
reference chain is explicit. The original request JSON is required for
worker output unless the capture already contains it.

```sh
python -m benchmarks.pocket_scoring "$CAPTURE" \
  --system-id "$SYSTEM_ID" --request "$REQUEST_JSON" \
  --receptor "$REFERENCE_PDB" --ligand "$REFERENCE_SDF" \
  --reference-chain "$REFERENCE_CHAIN"
```

The command emits JSON to standard output. Keep the report outside the
capture directory. The Python API returns `report.evaluation` for the pilot
ledger and `report.scores` for per-candidate audit. Each score extends
`OfflineReference` with continuous errors, pocket size, stereochemistry,
validity results and any reason a label could not be assigned. The report
includes both reference digests and the thresholds. Archive the source
release, curation decisions and system-to-reference assignment separately.

The provisional `monomer-static-v1` profile defines the pocket with **reference**
heavy atoms within 6 Å of any reference ligand heavy atom. The joint label
requires complete mapped pocket sidechains, matching stereochemistry, ligand
RMSD at most 2 Å, pocket backbone RMSD at most 1.5 Å and all 14 applicable
static checks from the pinned PoseBusters dock configuration. These cover
loading, chemistry, local geometry, protein distances and volume overlap.
Water and cofactor tests are outside the profile. The energy ratio is
deferred because it requires generating conformers. This is a restricted
pilot profile. A full validity assessment and final protocol remain open.

A failed check gives a negative label. Missing or ambiguous correspondence,
an incomplete validity report or an unusable reference gives a null label.
A wrong system ID or altered capture aborts the join. The reader verifies
the bank again and reconciles all attempts and candidates across both reads.
Ineligible candidates stay in the report without a score. No reference
labels or structures are passed to a worker.

### Verification on December 29, 2026

The [integration controls](../tests/test_pocket_scoring.py) re-encode the
stored fixture for a positive control and displace the reference ligand for
a negative control. They retain all three attempts and both candidates.
A 3 Å displacement gave 3.00 Å ligand error and a negative label. One
public receptor, 7RUI_7QZ, passed the preliminary parser check. Its own
archived SDF and protein yielded 23 pocket residues and 14 passing static
checks in a self-comparison. None of these controls measure prediction
accuracy. No pilot enrollment, inference or holdout access took place.

## Step 5 · Check references before prediction

```sh
python -m benchmarks.pocket_scoring --reference-only \
  --request "$REQUEST_JSON" --receptor "$REFERENCE_PDB" \
  --ligand "$REFERENCE_SDF" --reference-chain "$REFERENCE_CHAIN"
```

This mode reads no capture. It uses the same request, receptor, ligand and
pocket checks as the scorer. A readable reference yields a pocket size.
A rejected structure yields a reason and exit code 1. Supply an independently
curated original request. Deriving it from the file being checked can hide
missing residues or incorrect chemistry. Readability alone leaves source
quality, assembly curation, independence and pilot eligibility unverified.
