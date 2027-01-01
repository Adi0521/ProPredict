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
