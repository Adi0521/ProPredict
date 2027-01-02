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
for report in pairs sources structures trials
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

## Step 3 · Separate retention from protection

**Keeping the original 45 pairs together can move the problem.** With
all 23 original records required, protecting the 45 left 11 new pairs
across pools. Applying the same path rule to the whole primary roster
removed those 11 at the same pilot mix. Both allocations still split a
frozen joint group.

### How the comparison works

The [ten trials](pocket-c0-trials.csv) use the same 613 primary records
and four targets of 20, 60, 60 and 120. The [solver](../benchmarks/pocket_partition_trial.py)
maximizes standard or tag-only pilot slots. Each pilot receptor and
observed ligand group can appear once. The corresponding cap is 20%
within each later pool. Receptors and observed ligand groups each stay
within one pool. Every alternative also keeps all release ligand-50
groups outside c0 within a single pool. The original and other-cluster
controls reproduce the [prior assignment hashes](pocket-ligand-protection.csv)
for `none` and `all_except_c0`.

The [replay](../benchmarks/pocket_c0_trial.py) compares distinct primary
c0 score nodes from different observed ligand groups. It uses the full
release graph, including intermediates outside the roster. Two nodes
qualify if they share a neighbor at 50 or higher or remain connected
at 65. Direct links at 50 already fall within one observed group.
This yields 212 potentially crossing pairs. Exactly 45 crossed in the
original assignment. The other 167 have no evidence call here.

For each scenario, combine protected pairs transitively, including
repeated instances and links through unselected nodes. Protection gives
each such group at most one pool. Selection remains optional. For the
retention trials also require every original system on the protected
reviewed pairs, allowing it to change pools. The solver enforces the
minimum number of required records in each interchangeable bucket and
takes the required IDs first. The full-rule retention trial requires
the same 23 records as the 45-pair retention trial.

| Protection within c0 | Required records | Original pairs both present | Original crossings | New crossings | Standard or tag-only pilot slots | Largest later c0 share |
|---|---:|---:|---:|---:|---:|---:|
| Original allocation | 0 | 45 | 45 | 0 | 12 | 43.33% |
| Other clusters only | 0 | 26 | 21 | 32 | 12 | 46.67% |
| 8 core | 0 | 4 | 4 | 16 | 12 | 48.33% |
| 16 core and feature | 0 | 7 | 4 | 17 | 12 | 50.00% |
| 45 reviewed | 0 | 10 | 0 | 10 | 11 | 43.33% |
| 212 qualifying | 0 | 5 | 0 | 0 | 11 | 40.00% |
| 8 core | 15 | 45 | 37 | 19 | 11 | 50.00% |
| 16 core and feature | 19 | 45 | 28 | 17 | 10 | 51.67% |
| 45 reviewed | 23 | 45 | 0 | 11 | 9 | 45.00% |
| 212 qualifying | 23 | 45 | 0 | 0 | 9 | 52.50% |

Both present means that each node has at least one selected instance.
New crossings count qualifying pairs outside the original 45. Without
required records, the eight-core run omitted at least one endpoint
from every core pair. Requiring those 15 original systems kept all eight
pairs together and cost one simpler pilot slot. In the 212-pair run,
requiring all 23 records cost two simpler slots compared with free
selection. The largest later c0 share rose from 40% to 52.5%. That
broader label contains multiple observed groups, so it can exceed 20%.

### Interpretation and checks

Only the pilot mix is optimized. Other equally good solutions can have
different crossings and concentrations. Zero qualifying crossings still
leaves c0 across pools and one conflict under the current joint policy.
The 212-pair rule is a stress test. It has no independent validation as
a definition of a chemical series. Keep the frozen policy in place and
seek independent review before considering changes. No candidate was
enrolled, no split manifest was produced and no predictions were run.

Use the Step 1 command to reproduce all four generated tables.
A second replay matched all four byte for byte. The offline regression run passed 687 tests with three integration tests
deselected. The overlapping Boltz run passed 24 with two skipped.
Ruff checks and formatting passed.
