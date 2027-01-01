# Reference source audit · Issue #13

**December 29, 2026** · [Decision report](pocket-source-report.md) · [Coverage table](pocket-source-coverage.csv)

## Step 1 · Freeze the search and input evidence

The question was whether other public collections could broaden the source
pool beyond the four [primary-review records](pocket-review-policy.md).
I looked for a versioned roster, a way to trace each record to experimental
evidence, metadata for identifying overlap and gaps in representation, and
access without paid subscriptions. I checked release files separately from
documentation. No predictions, performance tables or holdout records were
used to rank sources.

### Exact search queries

These are the nine search strings as entered. Additional work followed
links from the returned pages and read public metadata directly.

1. `PLINDER protein ligand dataset release index parquet clusters quality download documentation`
2. `FoldBench protein ligand benchmark dataset download GitHub metadata protein small molecule cases`
3. `public protein ligand crystal structure datasets binding MOAD PDBbind curated quality benchmark access`
4. `high quality protein ligand X-ray benchmark curated electron density HiQBind Iridium Astex Diverse dataset download`
5. `RCSB PDB archive annual snapshot experimental structures validation reports ligand data downloads`
6. `HiQBind Zenodo protein ligand dataset metadata original structure prepared GitHub`
7. `Binding MOAD final release download database official bindingmoad`
8. `PDBbind refined dataset official download access registration pdbbind-plus`
9. `Astex diverse set 85 structures PoseBusters Zenodo 8278563 input data`

### Inputs examined directly

| Source | File or revision | Check |
|---|---|---|
| [PoseBusters and Astex](https://zenodo.org/records/8278563) | `posebusters_paper_data.zip` | Read only the two ID lists from the cached archive. |
| [PoseBusters final roster](https://github.com/maabuu/posebusters/files/14516485/posebusters_pdb_ccd_ids.txt) | Author-linked text file from [issue 16](https://github.com/maabuu/posebusters/issues/16) | Compared full PDB and ligand codes against the archive and the historical review. |
| [FoldBench](https://github.com/BEAM-Labs/FoldBench/blob/97ce797e7ad8bd44835392d6f0b4fea5557453b6/targets/interface_protein_ligand.csv) | `targets/interface_protein_ligand.csv`, commit `97ce797e7ad8bd44835392d6f0b4fea5557453b6` | Used the full roster. The file under `examples/targets` is a small example. |
| [PLINDER](https://cameo3d.org/plinder/PLINDER-2026-09/index/) | Dataset release `2026-09` | Read entry metadata, source revisions, system validation IDs and selected annotation and chain columns. No sequences or per-system structure archives were needed. |

SHA-256 values below identify the files inspected. The last two PLINDER
digests identify **local column projections** written with PyArrow 25.0.0.
Parquet encodings can differ for the same values.

```text
495a8f432ee5612c0dfa3cc582829f112bfca3c29dddc2db2c3a8dc7609e721c  posebusters_paper_data.zip
a69a7b6b9a5a52531933078ef983e6c069e3a987a1d7a733bd7d72cbe1793de6  posebusters_pdb_ccd_ids.txt
f0bf964ca1b9699e2036baa9bdfcc231e56181ec2a6df0f2eb24000e23cf3e0a  interface_protein_ligand.csv
fff64d7193d8bb290434a0f4654a8be30b58212ceb17e34a3d2030cc41c226e1  entry_metadata.parquet
de872166f2250061c2e15c8a734c2ae1da155fd5b7e6fe17d378052cebecb80d  entry_sources.parquet
328dde820c21372a5b76587b1bc5fa18a24889eb8d18eed3426e709f296a53bd  system_validation.parquet
f738352aada6522a73302e4c5990f0c1d976befb4ac09dba8f2798b52aef2afb  entry_chains.selected.parquet
cb2dc4fa73cc8e3687826c2be4a6ca72ea8ee7fa33019611ca4215ed1f356de6  annotation_table.review.parquet
```

### Counting method

- Collapse FoldBench assembly suffixes and count each PDB accession once.
  Compare accessions across sources. Exact accession overlap is a lower
  bound on relatedness. Separate depositions can represent related systems.
- Treat the PoseBusters final set as a subset. Exclude the **entire** 428
  from the FoldBench expansion count. For PLINDER's additional coverage,
  remove the union of those 428, all 85 Astex entries and all 554 FoldBench
  accessions. This order credits the smaller named benchmarks first.
- The broad comparison uses [PLINDER entry and chain metadata](https://plinder-org.github.io/plinder/dataset.html)
  for every source. Require human-only source taxonomy, monomeric state,
  X-ray diffraction, reported resolution above zero and at most 2.5 Å,
  and a single polymer chain annotated as protein. Count lengths strictly
  above 263 using the release's chain length. This approximate screen omits
  some checks in the original PDBe curation, including construct changes.
- The additional column counts distinct accessions with at least one PLINDER
  protein system marked as passing the source's own validation criteria,
  with one protein chain, one ligand chain, a proper ligand flag and zero
  covalent ligands reported. This is an entry-level comparison. Another
  ligand in the same deposition can satisfy it. An entry missing from the
  annotation table cannot count toward this column.
- Recheck the counts at each level. The entry table contains 259,015 IDs.
  The annotation table contains 1,076,340 rows across 141,761 PDB entries.
  Both the annotations and the validation table gave the same 611,929 system
  IDs. The [release overview](https://github.com/plinder-org/plinder) lists
  611,930 systems. This report uses the observed count and leaves the
  one-system difference unresolved.

### Checks on historical comparability

- The final PoseBusters file contains 308 distinct full codes, all present
  in the 428-record archive. Of the historical 63, it retains 2 of 4
  primary reviews, 31 of 48 sensitivity reviews and 8 of 11 unresolved
  records. Do not label the 63 as a sample of the final set.
- PLINDER's entry metadata covers all 63, while its ligand annotation
  table covers 62. Its source revision differs in major version for three
  entries from the [original deposit comparison](pocket-deposits.md).
  One declared length differs, 323 versus 98 for 7BJ6. This moves the
  count above 263 from 31 to 30. Keep the original denominator and length
  convention for the historical analysis.
- Of 554 FoldBench accessions, 542 also occur in the PLINDER annotation
  table. None of the 85 Astex entries occur in the 428 or FoldBench sets.
  All 85 occur in PLINDER. The sources cannot be added as independent sets.
