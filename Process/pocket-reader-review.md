# Reference reader review · Issue #13

## Step 1 · Isolate extra components in processed references

December 30, 2026. Of 219 records in primary review, 98 carry the
`extra_hetero` flag. The [historical queue](pocket-review-tiers.csv)
accounts for three, [Astex](astex-review.csv) for three and
[PLINDER](plinder-review.csv) for 92. The single [FoldBench](foldbench-review.csv)
primary record has no such flag. These are source records. Eligibility
and independence still require separate checks.

The [paired comparison](pocket-component-review.csv) covers **all seven**
primary records in the two collections with processed PoseBusters protein
and ligand files. The other collections use different source representations.
Their flags alone cannot establish a processed reader result.

| Processed reference | Strict reader | Diagnostic with distant components set aside |
|---|---|---|
| 7RUI_7QZ | Pass | Pass, no components set aside |
| 7U3J_L6U, 7XI7_4RI, 1S3V_TQD, 1V4S_MRK | Extra components | Pass, nine components across four files |
| 7RWO_7WN | Incomplete occupancy | Same rejection |
| 1XOZ_CIA | Insertion codes | Same rejection |

The offline diagnostic uses the archive's paired ligand and the existing
[inclusive 6 Å definition](pocket-scoring.md). It checks occupancy, alternate
locations and finite coordinates before considering any exclusion. A missing
protein pocket, a possible amino acid, an extra component without heavy atoms
or any extra heavy atom within 6 Å of a ligand heavy atom blocks the probe.
It retains the ordinary protein checks and returns only the inventory.
The nearest component set aside was 8.285 Å away in 7XI7_4RI.

In the CSV, an empty error field indicates a format pass. Each inventory
entry lists chain, component, author number with insertion code, heavy atom
count and minimum distance in Å, separated by colons. Distances are rounded
only for display. A failed probe sets nothing aside.

Distance alone cannot establish that a component is dispensable. Observed
sequences serve only as format controls. The [review policy](pocket-review-policy.md)
still requires independent verification of construct boundaries, component
roles and experimental support. No source bytes, scoring inputs, eligibility
decisions or pilot assignments changed. The strict replay reproduced the
63-row historical audit byte for byte and all nine Astex rejection reasons.

Reproduce with the [pinned archive](pocket-source-audit.md) and bench dependencies.

```sh
python -m benchmarks.component_review captures/pilot13/posebusters.zip > component-review.csv
cmp component-review.csv Process/pocket-component-review.csv
```
