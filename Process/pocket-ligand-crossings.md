# Three ligand components spanning trial pools · Issue #13

December 31, 2026. This follows the [partition trial](pocket-partition-trial.md#step-3--check-the-raw-recorded-ligand-similarities).
It uses the observed-link example with a 20% concentration cap in the
three later pools and distinct receptor and ligand groups in the pilot.
The pool names describe a size test. No manifest, reference decision,
holdout assignment, score cutoff or prediction changed.

## Step 1 · Reproduce the three crossings

The [offline check](../benchmarks/pocket_ligand_crossings.py) reproduces
the [stored assignment digest and metrics](pocket-partition-scores.csv),
reconstructs the ligand 50 components from the complete reciprocal score
graph and verifies their agreement with published labels on mapped review
records. No selected pair in different pools shares a score node or has a
recorded direct score of 50 or higher. A score node represents a release
ligand SMILES ID. Several structures can refer to the same node.

| Ligand 50 | Primary rows | Selected rows | Selected nodes | Pilot | Development | Calibration | Evaluation | Cross-pool row pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| c0 | 307 | 88 | 78 | 8 | 19 | 26 | 35 | 2,709 |
| c2 | 14 | 10 | 3 | 1 | 1 | 8 | 0 | 17 |
| c296 | 2 | 2 | 2 | 1 | 0 | 1 | 0 | 1 |

The [component table](pocket-ligand-crossings.csv) counts each unordered
pair of selected rows in different pools sharing the same release group
once. These are potential overlap indicators. They are not counts of
independent examples or verified leakage. In particular c0 covers 35,636
of the 63,568 score nodes in the release, of which 1,224 are represented
in the reviewed graph. Its 88 selected rows produce 99.3% of the counted
pairs. No other component crosses pools in this exact trial.

Use the same local snapshot and environment as the [unified screen](pocket-unified-screen.md).

```sh
export PYTHONPATH=.venv/pocket-deps
python -m benchmarks.pocket_ligand_crossings captures/pilot13 > crossings.csv
cmp crossings.csv Process/pocket-ligand-crossings.csv
```

## Step 2 · Trace the connections

The [path table](pocket-ligand-paths.csv) collapses repeated records to
distinct score nodes in each pool. All 2,141 unordered node pairs have
at least one intermediate node outside the reviewed roster on every
qualifying path. Otherwise the observed-link grouping would already
have connected them. The table shows one shortest path at 50 per pair.
Its edge scores are displayed to four decimal places. The higher-cutoff
columns recompute connectivity on the full graph, so a longer alternative
path can qualify even if the displayed path breaks. The score scale is
0 to 100. Missing retained direct scores are blank, never imputed as zero.

| Component | Cross-pool node pairs | Shortest path range in edges | Median | Connected at 55 | At 60 | At 65 | At 70 |
|---|---:|---:|---:|---:|---:|---:|---:|
| c0 | 2,137 | 2–27 | 9 | 1,352 | 324 | 39 | 0 |
| c2 | 3 | 2–3 | 2 | 3 | 1 | 0 | 0 |
| c296 | 1 | 2 | 2 | 0 | 0 | 0 | 0 |

- **c0** accounts for most of the incidence. Only 12 node pairs are
  two edges apart. Direct scores were stored for 25 of the 2,137 pairs.
  The highest stored scores, FUC–MAN and FUC–GAL, were both 43.48.
  These two pairs still connect through other ligands at 65. A single
  component contains both relatively short and very long connections.
- **c2** includes HCR in the pilot, DXC in development and eight DHT
  records in calibration. HCR–DXC scores 32.43 and DXC–DHT scores 32.81.
  No retained HCR–DHT score is available. All three pairs stay connected
  at 55. DXC–DHT also remains connected at 60.
- **c296** connects SKM and GG9 through node 54813. The direct score is
  30.77. The path through that node scores 52.94 and 55.10 and there is
  no path at 55. This is the most sensitive crossing to the release cutoff.

These are fingerprint relationships. They do not demonstrate shared
experimental binding modes or measured model leakage. We did not change
cutoffs in the trial. The extra thresholds are diagnostics.

```sh
python -m benchmarks.pocket_ligand_crossings captures/pilot13 --paths > paths.csv
cmp paths.csv Process/pocket-ligand-paths.csv
```

The 20 focused trial and crossing tests cover repeated nodes, omitted
scores, reciprocal checks, a path through an unreviewed node and a longer
alternative path surviving a higher cutoff.

## Step 3 · Can the three crossings be avoided?

[Repeat the allocation](pocket-ligand-protection.csv) for every subset of
the three labels. Restrict a protected label to at most one pool, allowing
any of its cases to be omitted. Keep the same 613 candidate rows, exact
20/60/60/120 targets, distinct observed endpoints in the pilot and 20%
later-pool caps on receptor and **observed** ligand groups. This separates
ownership of a broader label from the cap on the smaller observed groups.
The [previous broad trial](pocket-partition-trial.md) applied both ownership
and the cap to the broader groups. Its 20% infeasibility still holds.

The first objective maximizes the number of standard or tag-only pilot
slots. The other pilot slots require additional checks. No slot has been
approved. Equivalent optima can result in different crossings or shares.
The table shows examples, not uniquely necessary replacement clusters.

| Additional protection | Remaining shared ligand 50 labels in example | Maximum simpler pilot slots | Largest later ligand 50 share in example |
|---|---|---:|---:|
| None | c0, c2, c296 | 12 | 43.3% |
| c2 and c296 | c0 | 12 | 41.7% |
| All except c0 | c0 | 12 | 46.7% |
| c0 only | c1, c2, c296 | 8 | 93.3% |
| c0, c2 and c296 | c1 | 7 | 100% |
| Every ligand 50 label | None | 7 | 95% |

Protecting c2 and c296 alone leaves 2,987 cross-pool pairs in c0 in one
solution, up from 2,709. The number of shared labels can fall even as
the number of pairs grows. Locking just the three original groups can
also move the issue elsewhere.

### Lower bounds on concentration

To distinguish an arbitrary optimum from an unavoidable effect, minimize
the maximum fraction of any later pool in one protected group. Express
the fraction in integer units of 1/120. A 60-row pool contributes two
units per row and the 120-row pool one. Each concentration unit costs
21, more than all 20 possible pilot gains. Among minimum-concentration
solutions maximize standard or tag-only pilot slots. The solver used zero
relative gap. No additional broad-label limit was applied to the pilot.

- Protecting all release ligand 50 labels requires a worst share of at
  least **56.7%**. The best-balanced example contains 68 c0 records in
  the 120-row pool. One merged ligand group still spans pools.
- Protecting all merged ligand groups, which also keep frozen ligand links
  and accession relationships through excluded records, raises the minimum
  worst share to **93.3%**. The example has 112 of 120 records together.
- Both lower-bound examples have just one standard or tag-only pilot slot.
  The strongest constraints achieve zero ligand crossings while keeping
  the original joint conflict. Concentration and separation measure
  different problems.

```sh
python -m benchmarks.pocket_ligand_crossings captures/pilot13 --protect > protect.csv
cmp protect.csv Process/pocket-ligand-protection.csv
```

The targeted suite passed 669 tests with three integration tests deselected.
The overlapping Boltz run passed 24 with two skipped. Ruff passed.

## Step 4 · Test stronger paths inside c0

The [sensitivity table](pocket-ligand-sensitivity.csv) keeps all other
ligand 50 labels within a single pool. Only within c0, require each
full-release component at the indicated score cutoff to stay in one
pool. Raising this cutoff protects fewer paths. The observed-link
rule still keeps every recorded edge at 50 or higher between reviewed
nodes, including bridges through non-primary records. All target sizes
and the 20% observed-group caps remain in force. The objective maximizes
standard or tag-only pilot slots. The shares and pair counts below
describe one optimum each. They are not lower bounds.

| Cutoff within c0 | Simpler pilot slots | Largest c0 share of a later pool | Cross-pool c0 record pairs | Two-step pairs at 50 |
|---|---:|---:|---:|---:|
| 50 | 7 | 95.0% | 0 | 0 |
| 55 | 9 | 95.0% | 1,295 | 0 |
| 60 | 11 | 38.3% | 1,906 | 9 |
| 65 | 11 | 35.0% | 2,789 | 6 |
| 70 | 12 | 45.0% | 2,778 | 11 |

A two-step pair has a common neighbor at 50 or above on both edges
in the full release, even if the neighbor is absent from the review.
This table counts record pairs, including repeats. Step 2 counted
distinct score nodes in the original assignment. These rows are new
allocations. The same direct-score and group protections apply throughout.

### Decision

Keep the existing split policy and hold off on enrollment. Retain c2
and c296 together within their respective groups in future feasibility
tests. That is inexpensive in this trial. Do not use a single threshold
increase to declare c0 safe. Some of its paths are long, while others
connect through only one intermediate node. A useful independent review
would examine those shortest connections and the 39 original c0 node
pairs still connected at 65. The [path ledger](pocket-ligand-paths.csv)
identifies both. No biological series assignment was inferred.

The 56.7% bound in Step 3 applies with **every** release ligand 50 label
protected. It is not a bound for c0 alone. All alternatives still split
the original joint component, and the underlying 613 rows still require
reference adjudication. Selecting a different threshold after seeing the
counts would require a separate justified protocol decision before any
evaluation.

```sh
python -m benchmarks.pocket_ligand_crossings captures/pilot13 --sensitivity > sensitivity.csv
cmp sensitivity.csv Process/pocket-ligand-sensitivity.csv
```

### Focused review and verification

The [focused c0 ledger](pocket-ligand-c0-review.csv) contains 45 distinct
node pairs across 18 component codes. Twelve pairs are two edges apart
at 50, 39 remain connected at 65 and six satisfy both conditions. This
is a review priority list for the original example only.

```python
import pandas as pd

paths = pd.read_csv("Process/pocket-ligand-paths.csv")
focus = paths.loc[paths.cluster.eq("c0") & (paths.steps.eq(2) | paths.connected_65)]
focus.sort_values(["steps", "node_path"]).to_csv(
    "Process/pocket-ligand-c0-review.csv", index=False, float_format="%.6f"
)
```

The four computed tables reproduced byte for byte. The final regression
suite passed 670 tests with three integration tests deselected. The
overlapping Boltz run passed 24 with two skipped. Ruff passed.
