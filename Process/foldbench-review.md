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

## Step 2 · Verify the archived evidence

The [source review](foldbench-review.csv) retains all 27 matched interfaces.
One reached primary review, 23 reached sensitivity review and three were
unresolved due to unsupported residues. Twenty of the sensitivity reviews
have alternate positions, 20 have incomplete backbone occupancy and seven
have internal gaps. These flags overlap. The sole primary review,
[7UAD](https://www.rcsb.org/structure/7UAD), has 324 declared positions
and missing terminal observations. Independent checks of the construct,
ligand role and local experimental evidence are still pending.

The [FoldBench repository](https://github.com/BEAM-Labs/FoldBench) links
the [original reference archive](https://drive.google.com/file/d/17KdWDXKATaeHF6inPxhPHIRuIzeqiJxS/view).
I retained just the 30 assembly CIFs from the accession screen. The files
use anonymized entry IDs, so the check pairs files by their roster names
and verifies both listed chains. For all 27 exact matches, 45,788 protein
and 630 ligand heavy atom sites agree with the [versioned deposits](https://www.rcsb.org/docs/programmatic-access/file-download-services).
Compare label chain, sequence index, component, atom, element and alternate
position. Require equal occupancy and at most 0.002 Å difference per
coordinate in the saved frame. No fitting or rewriting is used. This
comparison covers these two chains only. It does not validate the strict
reader, the experimental density or the biological role of other components.

To reproduce, use the same bench and pocket extras and sources directory
as in [the PLINDER review](plinder-review.md), including the full
[annotation table](pocket-ligand-links.md). Inside `captures/pilot13/foldbench`,
place the assembly CIFs in `native/`, the 30 versioned mmCIF files in
`plinder-deposits/` and the 27 matched SDFs in `plinder-sdf/` using the
same naming scheme as before. Extract the SDF bytes by accession and
ligand asymmetric chain from the release's [ligand archives](https://cameo3d.org/plinder/PLINDER-2026-09/ligand_archives/).
The following directory digests use the PLINDER review convention.

```text
439c8adfc3a1f9b0eaabf981800d81155d944c2ef5efd3e99b240b4e50788aae  native/*.cif
3b21e0f0baa5398da62da2ac5b02356abe35911d0cea57b7671820b57bb80b3b  plinder-deposits/*.cif.gz
3f14def2da7286c37010df5316316278c877aa87f0f3eaa567fd81d8bb2d43b4  plinder-sdf/*.sdf
```

```sh
python -m benchmarks.foldbench_review captures/pilot13 > review.csv
cmp review.csv Process/foldbench-review.csv
```
