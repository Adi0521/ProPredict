# Reviewing the 45 priority c0 pairs · Issue #13

January 1, 2027. This is an offline, exploratory review of the
[original 20% trial](pocket-ligand-crossings.md#focused-review-and-verification).
The 45 pairs were selected because they are two steps apart at 50, still
connected at 65, or both. These are cross-pool pairs in one particular
allocation. No model outcomes, enrollment decisions or holdout data
entered the review.

## Step 1 · Resolve the actual depositions

[Replay the observed-link trial](../benchmarks/pocket_c0.py) and require
the regenerated focus file to match byte for byte. Assign C01–C45 in
the frozen focus order. Match both numeric score IDs, component codes,
trial pools and multiplicities. The [expanded ledger](pocket-c0-pairs.csv)
has 73 record comparisons. The [source table](pocket-c0-sources.csv)
contains 23 selected systems, 22 distinct PDB entries and 18 ligand
score nodes with 18 component codes. Two MAN instances share a deposit.
GSH and UB7 each occur in three systems. Assess the relationship once
per distinct score-node pair.

Verify each compressed deposit hash, accession, exact major and minor
revision, chain and component ID before reading the archived component
name, type, structure title and first citation DOI. Eighteen of the 22
entries have a first DOI, with 17 distinct values. No comparison has
the same recorded DOI on both sides. A missing or different citation
cannot rule out a shared series. The titles and names are metadata
from the pinned [source snapshot](pocket-unified-screen.md), independent
of the similarity paths but subject to the original annotations.

Use the same bench and pocket environment and capture layout.

```sh
export PYTHONPATH=.venv/pocket-deps
python -m benchmarks.pocket_c0 captures/pilot13 --output captures/pilot13/unified/c0
for report in pairs sources
do
  cmp "captures/pilot13/unified/c0/pocket-c0-$report.csv" "Process/pocket-c0-$report.csv"
done
```

## Step 2 · Review each relationship

The [45 evidence calls](pocket-c0-evidence.csv) include the two component
codes, a provisional category and a reason for every pair. I made these
calls from the deposited identities and a [graph comparison](pocket-c0-structures.csv).
The original trial and path lengths were visible. This is a retrospective
Codex review without human adjudication or confirmation of a common
medicinal chemistry program. RCSB component pages cross-check PDB
identities and do not constitute independent experimental replications.

| Evidence | Node pairs | Record pairs | Use in the comparison |
|---|---:|---:|---|
| Specific shared core | 8 | 11 | Protect first |
| Shared feature or broad class | 8 | 13 | Add in a conservative sensitivity check |
| Limited structural support | 29 | 49 | Keep existing protections and review if later evidence emerges |

**Specific core.** C01–C03, C13 and C14 link [FUC](https://www.rcsb.org/ligand/FUC)
with [GAL](https://www.rcsb.org/ligand/GAL), [MAN](https://www.rcsb.org/ligand/MAN),
[GCS](https://www.rcsb.org/ligand/GCS), [XGP](https://www.rcsb.org/ligand/XGP)
or [NAG](https://www.rcsb.org/ligand/NAG). These share a substituted
pyranose framework. Stereochemistry and substitutions differ. C05 links
[ALG](https://www.rcsb.org/ligand/ALG) and [RPI](https://www.rcsb.org/ligand/RPI)
through a guanidino-containing chain. C06 links [SRO](https://www.rcsb.org/ligand/SRO)
and [ZCW](https://www.rcsb.org/ligand/ZCW) through a substituted indole.
C08 links [GTQ](https://www.rcsb.org/ligand/GTQ) and [UB7](https://www.rcsb.org/ligand/UB7)
through the benzoic acid framework.

**Shared feature.** C10–C11 and C15–C17 involve [FRU](https://www.rcsb.org/ligand/FRU),
a furanose compared with pyranoses. C07 and C09 share a phenyl ring
with UB7. C12 links [GPP](https://www.rcsb.org/ligand/GPP) and XGP by
phosphate chemistry. These are weaker reasons to keep records together.
The other 29 cases have only short matches, including paths connecting
sugars, indoles and glutathione-related components. No call establishes
that two systems are independent or suitable references.

**Structural check.** Verify each archived SDF hash and atom count. Use
[RDKit FindMCS](https://www.rdkit.org/docs/source/rdkit.Chem.rdFMCS.html)
to maximize the number of atoms in a connected common graph, matching
elements and exact bond orders, requiring whole rings and matching
ring bonds to ring bonds. A timeout stops the review. Do not require
matching chirality or formal charge. This choice can overstate the
similarity of stereoisomers or different ionization states. The complete
ring requirement can understate the resemblance of different sugar rings.
The atom counts are supporting evidence. No numerical threshold defines a
series. Core pairs shared 8–11 atoms, feature pairs 3–6 and the remaining
pairs 2–4. The ranges overlap. All repeated comparisons gave the same
count within a pair. Blank direct scores in the original ledger remain
unknown.

Use the Step 1 command with the checked-in evidence file. Also compare
`pocket-c0-structures.csv` in the output directory against the Process
copy. The human-readable evidence file is an input, verified against
the expanded pairs. The 24 focused tests passed, including incomplete
graph results and missing or misidentified calls.
