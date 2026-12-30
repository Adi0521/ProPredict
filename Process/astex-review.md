# Astex Diverse review · Issue #13

December 30, 2026. This review follows the [FoldBench assessment](foldbench-review.md).
It uses the same metadata rules and checks identity before assessing
reference quality. The pilot manifest remains separate.

## Step 1 · Recover the intended ligand for each accession

The [PoseBusters paper archive](https://zenodo.org/records/8278563)
contains the 85 Astex Diverse records and a separate 428-entry benchmark.
I used the Astex roster and processed files distributed with that archive.
The archive digest and September 2026 PLINDER snapshot are pinned in
the [source audit](pocket-source-audit.md).

All 85 accessions are distinct and outside both the 428-entry benchmark
and FoldBench. The original PLINDER queue excluded the full Astex roster.
The [screen](astex-screen.csv) keeps one row per Astex ID in archive order.

| Disposition | Records |
|---|---:|
| Outside the human single-protein monomer and X-ray quality screen | 66 |
| Listed ligand identified but system fails the PLINDER criteria | 10 |
| Exact ligand and qualifying system | 9 |

All 19 broadly matching records had a unique accession and component
match. Five of the nine qualifying records exceed the historical median
length of 263. In 1V4S two systems pass the metadata screen. Only the
listed MRK component enters review. The other system is excluded.
The screen retains leading zeros in component codes such as 097.

Reproduce from the repository root using the bench extra, the original
archive at `captures/pilot13/posebusters.zip` and the [metadata files](plinder-review.md)
in `captures/pilot13/sources`, including the full
[annotation table](pocket-ligand-links.md).

```sh
python -m benchmarks.astex_queue captures/pilot13/sources > screen.csv
cmp screen.csv Process/astex-screen.csv
```
