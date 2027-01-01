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
