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
