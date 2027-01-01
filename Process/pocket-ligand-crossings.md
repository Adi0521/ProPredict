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
