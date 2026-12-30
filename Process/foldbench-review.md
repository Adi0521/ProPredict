# FoldBench review · Issue #13

December 30, 2026. The [previous review](pocket-ligand-second-review.md)
left fewer than 20 groups with primary reviews. This assessment checks
FoldBench alone against the same provisional rules. It changes no roster,
split, cutoff or prediction.

## Step 1 · Verify the listed interfaces

The [pinned FoldBench roster](https://github.com/BEAM-Labs/FoldBench/blob/97ce797e7ad8bd44835392d6f0b4fea5557453b6/targets/interface_protein_ligand.csv)
contains 558 interfaces at 554 PDB accessions. Its SHA-256 matches the
[source audit](pocket-source-audit.md). The original PLINDER queue already
excluded the entire roster. Exclude the full PoseBusters archive by accession
and use the same PLINDER release, human single-protein monomer screen,
X-ray resolution limit and validation flags. The
[interface ledger](foldbench-screen.csv) keeps every input row.

| First disposition | Interfaces | Accessions |
|---|---:|---:|
| Already in the PoseBusters archive | 28 | 27 |
| Outside the broad metadata screen | 390 | 387 |
| Broad screen passed, no qualifying PLINDER system | 110 | 110 |
| Different ligand code | 1 | 1 |
| Different ligand chain | 2 | 2 |
| Exact match | 27 | 27 |

The earlier accession-level count of 30 falls to 27 when requiring the
listed assembly, both chain instances and ligand code. Ten of those 27
exceed the historical median length of 263. In [8QQA](https://www.rcsb.org/structure/8QQA)
and [9BBH](https://www.rcsb.org/structure/9BBH), both D and E contain the
named component. FoldBench specifies E, while only D passes the release
validation flag. [7OYP](https://www.rcsb.org/structure/7OYP) specifies
3I4 on C. The qualifying system has 4J8 on D. The ledger shows the
alternative qualifying system for each mismatch to explain its exclusion.
None is substituted for the requested interface.

Run from the repository root against the [local metadata snapshot](plinder-review.md)
with the bench extra. The shared filter also reproduced the ordered IDs
of the original 1,875-system PLINDER review.

```sh
python -m benchmarks.foldbench_queue captures/pilot13/sources > screen.csv
cmp screen.csv Process/foldbench-screen.csv
```
