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

## Step 2 · Check source and processed observations

The [nine-record audit](astex-review.csv) applies both the
[PLINDER source checks](plinder-review.md) and the [historical comparison](pocket-deposits.md)
of processed PDB and SDF files against the exact first-major deposit.
If tiers disagree, retain the more restrictive one and preserve both
sets of reasons. Here all nine classifications agreed.

| Review tier | Records | Main findings |
|---|---:|---|
| Primary review | 3 | All have extra non-water components. Two also lack terminal positions. |
| Sensitivity review | 5 | All have internal gaps. One also has incomplete pocket occupancy. |
| Unresolved | 1 | 1S19 has positions observed only at zero occupancy. |

The processed files had unique position matches for all 20,741 protein
heavy atoms, 35 additional non-water heavy atoms and 251 ligand heavy
atoms. Matching observed positions does not establish complete coverage
or experimental support.

**No processed reference passed the current strict reader.** Among
the primary reviews, 1S3V and 1V4S were rejected for additional
components and 1XOZ for insertion codes. 1V4S has seven missing
terminal positions and 1XOZ has 38. The remaining records first failed
on noncontiguous numbering (three), incomplete occupancy (two) or
additional components (one). I preserved these results separately from
the provisional tiers. No parser behavior or eligibility rule changed.

### Reproduction

Use the bench and pocket extras and the original archive. For each
matched ID, put the exact [versioned mmCIF](https://www.rcsb.org/docs/programmatic-access/file-download-services)
and [PLINDER ligand archive](https://cameo3d.org/plinder/PLINDER-2026-09/ligand_archives/)
SDF under `captures/pilot13/astex/` following the [PLINDER naming and
digest conventions](plinder-review.md). The processed files are read
directly from the Astex subdirectory of the pinned ZIP. Replaying the
historical archive mode also reproduced its 63-row report byte for byte.

```text
2603c8b4a4fe2963e09a8a1180a0e8efbbb0253448f35b5e46e5bf0120d40f50  plinder-deposits/*.cif.gz
8710910ea524ae1bf4987a69c90459375e6d415646a5bab040d5e70afa438d77  plinder-sdf/*.sdf
```

```sh
python -m benchmarks.astex_review captures/pilot13 > review.csv
cmp review.csv Process/astex-review.csv
```
