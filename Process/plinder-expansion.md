# Additional single-taxon review · Issue #13

## Step 1 · Verify the expansion queue and retrieve its inputs

December 31, 2026. Apply the [revised metadata screen](pocket-review-policy.md)
to the frozen [PLINDER 2026-09 release](plinder-review.md). Use only direct
source-review rows with one positive source taxonomy ID other than 9606.
Taxonomy is a metadata stratum. It does not verify the source organism or
the construct. Keep the existing exclusions for the other named collections
and all manual holds. The [loader](../benchmarks/plinder_expansion.py)
rejects repeated system IDs, conflicting versions and overlap with the
original PLINDER queue by system or accession.

The 2,156 systems cover 1,940 deposits. Of these, 1,820 contribute a
single system and 120 contribute more than one. A shared file or a repeat
instance does not establish independent evidence.

The local folder is `captures/pilot13/other-single/`. Keep it separate
from the historical files. The input identifiers are reproducible offline.

```sh
python -m benchmarks.plinder_expansion captures/pilot13 --queue > queue.csv
```

For accession `abcd` and pinned revision `M-m`, use the exact
[versioned wwPDB archive](https://files-versioned.wwpdb.org/pdb_versioned/data/entries/)
path `bc/pdb_0000abcd/pdb_0000abcd_xyz_vM-m.cif.gz` and save the basename
in `plinder-deposits/`. The archive supplied 1,930 exact revisions. For
22HH, 6U6A, 7EZL, 7JIW, 8FI4, 8FI6, 8U2R, 8U2T, 9IFZ and 9WGO the
directory listed a later minor revision only. Retain those ten systems
as unresolved without substituting newer coordinates.

Use the 723 distinct middle-character pairs to select `bc.parquet` from
the [PLINDER ligand archives](https://cameo3d.org/plinder/PLINDER-2026-09/ligand_archives/)
under `shards/`. The extraction requires a unique match on accession
and asymmetric ligand chain. All 2,016 distinct SDFs were recovered.

```sh
python -m benchmarks.plinder_expansion captures/pilot13 --extract
```

SHA-256 checksums follow the [earlier directory convention](plinder-review.md).
The queue hash covers the CSV bytes.

```text
7526b44f5440fe693830f8204359c3b35dca78e752b41ded93b3c23b4f205e02  queue.csv
90cb3324b9d68a83576154e7e1c5f9b17969e95851d616213d9a86f567674507  plinder-deposits/*.cif.gz
37c85900c2ef410038fd90771b37b05ea92fa5ff7a29a83ab02e0abe602f0e09  shards/*.parquet
0f56bf81580bf55c4340997536c03b9af5315c775cef0b7352c08f8a236d23da  plinder-sdf/*.sdf
```
