# How scarce are candidates outside the largest group? · Issue #13

December 31, 2026. This offline feasibility comparison follows the
[grouping decision](pocket-dimensions.md). It uses the existing review
roster and no prediction outcomes. The manifest, existing split rule and
reference decisions remain unchanged. No rows are enrolled or held out.

## Step 1 · Measure the effect of the available records

[Count the same component](../benchmarks/pocket_sparsity.py) in every
stratum, identified by its largest number of primary reviews in the full
graph. The [observed counts](pocket-sparsity.csv) show 206 of 4,110 direct
records outside it (5.01%). Of these, 27 are primary reviews, 152 are
sensitivity cases and 27 are unresolved. The outside fractions for
human and other single-taxonomy records are 4.94% and 5.08%. PLINDER
accounts for 4,031 of the 4,110 records. This snapshot cannot establish
a general frequency for new sources or for manual metadata holds.

[Repeat the calculation](pocket-sparsity-bridges.csv) on subsets of the
graph. Fix the release labels and explicit edge list. Count only the
same 613 primary cases. With primary vertices alone, 460 are in the
largest piece and 153 are outside. Adding 3,497 sensitivity and unresolved
vertices connects 126 more primary cases to that piece. Adding 174
historical-only vertices leaves that count unchanged. The scarcity of
separate components depends on which intermediate links the policy keeps.
These observations do not justify ignoring possible leakage via excluded
records. Release labels themselves still include indirect relationships.

Use the [unified snapshot](pocket-unified-screen.md) and bench and pocket
dependencies from the repository root.

```sh
export PYTHONPATH=.venv/pocket-deps
python -m benchmarks.pocket_sparsity captures/pilot13 > sparsity.csv
python -m benchmarks.pocket_sparsity captures/pilot13 --bridges > bridges.csv
cmp sparsity.csv Process/pocket-sparsity.csv
cmp bridges.csv Process/pocket-sparsity-bridges.csv
```

The 11 focused tests include controls for a fixed comparison group across
strata and counting only primary members when bridge rows are restored.

## Step 2 · Test selection before combining dimensions

This [counterfactual trial](../benchmarks/pocket_partition_trial.py)
keeps every protein, pocket, receptor and ligand assignment from the
[dimension audit](pocket-dimensions.md). Build these over all 4,284
vertices, including historical and excluded rows. Only the 613 current
primary reviews can occupy slots. A selected receptor group may appear
in just one pool, and the same holds for each ligand group. Thus every
selected system sharing either endpoint stays together. The single
proposed change is to allow an unselected record to touch different
pools through **different dimensions**. Under the current rule this would
still be a conflict. The existing split check has not been relaxed.

We tried the proposed 20/60/60/120 slots, using the names only as size
labels. Require distinct receptor and ligand endpoints among the 20
pilot cases. In the other pools limit any one receptor or ligand group
to 10, 20, 30, 40, 50 or 100 percent of that pool. These exploratory
values test sensitivity to concentration. None is an accepted cutoff.
The integer program maximizes pilot slots with standard or tag-only
review status. It has no outcome data, no quality objective for later
pools, and no objective to minimize discarded bridges. Within a bucket
of identical endpoints and priority, take system IDs in sorted order.
SciPy 1.15.3 solved the programs with zero relative gap. No random
sampling was used. Equally optimal examples can differ across solvers.

The [trial results](pocket-partition-trial.csv) contain aggregate counts
and an assignment digest for reproducibility. Two illustrative cases:

| Ligand rule | Cap | Slots | Unselected | Omitted rows touching two pools | Standard or tag-only pilot slots |
|---|---:|---:|---:|---:|---:|
| Frozen ligand groups | 20% | 260 | 353 | 154 | 16 |
| Also keep ligand 50 components intact | 40% | 260 | 353 | 202 | 1 |

The broader case takes the union of all frozen ligand links and published
ligand 50 components. It fails at 10%, 20% and 30%. At 100% an example
places all 120 evaluation-size slots in one ligand group. Exact counts
of unselected bridges refer to single primary rows with both endpoints
assigned to different pools. Longer paths can remain. The assignment
checks separately verify counts, caps and protected dimensions. Each
feasible trial crosses one frozen joint group. Under the unchanged rule,
none is permissible. Even the 20% example has 174 construct and 63
component reviews among 260 slots. These are upper bounds on feasibility
before adjudication, with no claim of independent sample size.

```sh
python -m benchmarks.pocket_partition_trial captures/pilot13 > trial.csv
cmp trial.csv Process/pocket-partition-trial.csv
```

Nine focused tests passed, including infeasibility, same-pool repeats,
cross-pool conflicts, skipped bridges and stable results under reordered input.

## Step 3 · Check the raw recorded ligand similarities

The existing ligand pair ledger was constructed to connect different
starting groups. It does not enumerate every similarity inside the
largest starting group. Reusing it alone after separating that group
can miss links. We therefore checked the [pinned score graph](pocket-ligand-links.md)
for all reviewed records with a mapped ligand, using the existing
reciprocal ECFP4 Tanimoto score scale of 0 to 100. All primary ligands
must map. Count unordered selected record pairs in different pools
with a recorded score of at least 50. Repeated copies of the same score
node already share the ligand 70 label and cannot cross pools.

The [score audit](pocket-partition-scores.csv) compares three policies.
Each preserves the full receptor grouping and the original ligand links.
The concentration cap is the largest permitted fraction of any later
pool occupied by one receptor group or one ligand group. The pilot
always uses 20 distinct groups of each kind.

| Added ligand protection at a 20% cap | Fits 20/60/60/120 | Direct pairs crossing at 50 or above | Release ligand 50 groups crossing | Standard or tag-only pilot slots |
|---|---|---:|---:|---:|
| None beyond the frozen ligand groups | Yes | 58 | 4 | 16 |
| All observed links at 50 or above within the reviewed graph | Yes | 0 | 3 | 12 |
| Full release ligand 50 components | No | — | — | — |

The first example permits a recorded cross-pool similarity of 65.2.
For the second, form connected ligand groups with every observed
link at 50 or above, including paths through non-primary records.
The example fills the 120-slot pool with 24 receptor and 55 ligand
groups. Of 353 skipped primary records, 160 touch two pools through
different dimensions. Three broader ligand 50 components remain
shared through paths outside the reviewed graph. Under the full release
rule the first feasible cap on this grid is 40%. The grid is exploratory
and does not identify the exact minimum feasible cap.

**Implication for the pilot.** Keep all 613 cases available for review.
The 27-case list is a conservative starting point under the current
policy. It cannot establish how sparse future sources would be.
Before considering a change, examine the three broader components and
the proposed separation of mixed paths through skipped rows. Check
the quality bottleneck independently. In the second 20% example, 178
slots have construct questions and 63 have component questions. Even
a favorable grouping result cannot resolve those questions. Two hundred
and sixty slots do not imply 260 eligible or independent systems.
Any change requires a dated protocol amendment, a new split check and
another audit on the adjudicated roster before predictions. No assignment
from these trials is authorized for use.

```sh
python -m benchmarks.pocket_partition_trial captures/pilot13 --scores > scores.csv
cmp scores.csv Process/pocket-partition-scores.csv
```

The full score table reproduced byte for byte and the original trial
rows and assignment digests matched. The regression suite passed
657 tests with three integration tests deselected. The overlapping
Boltz run passed 24 with two skipped. Ruff lint and formatting passed.
