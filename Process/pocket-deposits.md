# Reference deposition review · Issue #13

## Step 1 · Check sequence coverage

The [63-record review queue](pocket-reference-audit.csv) is fixed. This
audit uses the deposited experimental models from the
[RCSB PDB archive](https://www.rcsb.org/docs/programmatic-access/file-download-services).
The [coverage check](../benchmarks/deposit_coverage.py) joins declared
polymer positions to observed heavy atoms through the deposited chain and
[sequence index](https://mmcif.wwpdb.org/dictionaries/mmcif_pdbx_v50.dic/Items/_atom_site.label_seq_id.html).
It separates unobserved positions inside the observed span from missing
termini. A position with only zero occupancy is recorded separately.

Of 26 processed records with numbering gaps, 23 also have internal positions
without deposited heavy atoms. Three have continuous internal coverage
despite breaks in the author numbering. Those three require a correspondence
review before assigning a missing-residue reason. Of all 63, 55 have missing
terminal positions. An exact comparison against the observed sequence alone
can therefore miss differences from the declared construct. None of these
counts establish whether an unobserved residue would be inside a pocket.
