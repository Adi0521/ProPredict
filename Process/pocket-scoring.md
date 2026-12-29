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
