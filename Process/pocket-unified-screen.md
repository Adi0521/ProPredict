# Unified pocket screening · Issue #13

December 31, 2026. This is an offline reference screening and triage tool.
It has no authority to enroll a system, change the scoring profile, choose a
split or launch predictions. Every stage is recorded here. Earlier CSVs
remain historical controls.

## Step 1 · Freeze a common policy

[Version 1](../benchmarks/pocket_screen_v1.json) uses the
[revised eligibility criteria](pocket-review-policy.md), the PLINDER
2026-09 snapshot and the existing inclusive 6 Å pocket. The maximum X-ray
resolution is 2.5 Å and source ligand correspondence allows 0.002 Å per
axis. The [loader](../benchmarks/screen_policy.py) validates positive
finite thresholds, an exhaustive non-overlapping set of flags, allowed
grouping fields and priority order. It hashes the validated policy for
provenance. Use a separate JSON file to compare screening policies.

The current profile only supports monomeric X-ray records with one protein
chain in the annotated system, one proper ligand, zero covalent ligands and
passing source validation. Those constraints are fixed in this version.
A change in scientific scope requires explicit implementation and review.
Historical commands and scored thresholds remain unchanged.

## Step 2 · Normalize the four frozen rosters

[Adapters and gates](../benchmarks/screen_roster.py) use the original
[PLINDER](plinder-review.md), [FoldBench](foldbench-review.md) and
[Astex](astex-review.md) audit inputs. Both archive lists come from the
SHA-256 checked PoseBusters ZIP. FoldBench retains the assembly and both
chain instances. For archive records require a unique accession and ligand
code match in the **unfiltered** annotations. No first-passing substitute.
Where all systems at an accession already fail, report the mismatch and
the failed gates together. Otherwise hold ambiguous identities.

Apply method, resolution, assembly state, polymer type, receptor type,
chain count, covalent count, validation, annotation completeness, proper
ligand count and atom-count checks in that order. Multiple protein copies
in the entry, additional annotated ligand chains, and mixed or unknown
taxonomy stay visible for review. Keep both single-taxonomy strata.
Reserve named accessions in PLINDER, then count each exact named system
once in PoseBusters, Astex, FoldBench order. Retain every alias in the
ledger. Metadata routes are mutually exclusive.

| Roster | Inputs | Excluded | Reserved | Duplicate | Manual | Direct |
|---|---:|---:|---:|---:|---:|---:|
| PLINDER | 611,929 | 591,868 | 2,356 | 0 | 13,674 | 4,031 |
| PoseBusters | 428 | 337 | 0 | 0 | 61 | 30 |
| Astex Diverse | 85 | 67 | 0 | 0 | 8 | 10 |
| FoldBench | 558 | 450 | 0 | 13 | 56 | 39 |

The 4,031 direct PLINDER IDs reproduce the union of the earlier human
and other-single reviews. The 79 named records include 29 other-single
records. These counts describe exact source matches. The historical
processed-receptor review used different criteria and is preserved separately.

## Step 3 · Check the same deposited evidence

[Shared evaluation](../benchmarks/screen_evidence.py) reuses the source
audit for all four datasets. It requires the recorded accession and exact
major and minor revision, checks the assembly and chain instances, measured
coverage, ligand coordinate correspondence, occupancy and local pocket.
The policy controls radius, tolerance and flag assignment. The historical
audit and scoring defaults are unchanged. Missing or malformed evidence
cannot produce a primary review.

For every primary review, separately check author position mapping,
terminal annotations where needed, and the component inventory including
possible cofactors and other targets. Retain all holds even when the
initial tier is primary. Additional non-water components are recorded.
Their presence alone does not remove a system. A component inside the
pocket sends it to sensitivity review under v1.

This comparison is at the deposited-source level. It makes no claim about
the processed archive receptor, FoldBench native file, density, or suitability
for scoring. Those independent checks still apply before enrollment. The
shared checks and historical defaults passed 66 focused tests.

## Step 4 · Reproduce the offline run and reuse evidence

Use the project environment with the pocket audit dependencies installed.
From the repository root run

```sh
export PYTHONPATH=.venv/pocket-deps
python -m benchmarks.pocket_screen captures/pilot13 --workers 6
```

The [runner](../benchmarks/pocket_screen.py) only reads local inputs.
The capture root holds `posebusters.zip`, the existing `sources/` snapshots
and the original paired `plinder-deposits/` and `plinder-sdf/` directories.
Search those pairs independently in the root, `other-single/`, `astex/`,
`foldbench/`, then `unified/`. For the extra named matches I filled the
last pair from the [versioned archive](https://files-versioned.wwpdb.org/pdb_versioned/data/entries/)
and [release ligand shards](https://cameo3d.org/plinder/PLINDER-2026-09/ligand_archives/).
Use the middle two accession characters as the shard name. Extract only
the matching PDB ID and ligand asym ID, exactly one SDF. Keep
`pdb_0000<entry>_xyz_v<major>-<minor>.cif.gz` and `<entry>_<asym>.sdf`.
The local captures and cache are outside version control.

Outputs default to `unified/results/`. The ledger accounts for every
roster ID. The evidence table includes both file hashes. The provenance
file records metadata digests, dependency versions, policy, evidence code
and the ordered set of evidence keys. Each [cache entry](../benchmarks/screen_cache.py)
also depends on the exact candidate and both file contents. Missing files
are distinguished from present files. Corrupt checksums trigger recomputation.
The cache is an optimization for trusted local snapshots. Source files
must stay fixed during a run. Use `--no-cache` to bypass reads and writes,
`--output PATH` for an independent replay or `--policy FILE` to compare
another validated configuration. Timing and hit counts go to stderr.

## Step 5 · Rescreen and compare the controls

Added 43 exact deposited versions and 43 corresponding release SDFs under
`unified/`. The [summary](pocket-unified-summary.csv) covers all roster
routes and direct source tiers. Count each stage separately. The [named
evidence](pocket-unified-named.csv) lists all 79 exact named matches.
The [provenance](pocket-unified-provenance.json) pins this run. The full
ledger and evidence table are regenerated locally by the command above.

| Direct source | Primary review | Sensitivity review | Unresolved |
|---|---:|---:|---:|
| PLINDER | 601 | 2,602 | 828 |
| PoseBusters | 3 | 23 | 4 |
| Astex Diverse | 4 | 5 | 1 |
| FoldBench | 5 | 30 | 4 |
| Total | 613 | 2,660 | 837 |

Compare by unique system ID on source tier, blocking reasons, sensitivity
reasons and review notes. The earlier 4,031 PLINDER rows including the
[pinned replacements](plinder-pinned-revisions.csv), 27 FoldBench and
nine Astex controls agree in all four fields. There is no corresponding
like-for-like processed-file comparison for the new PoseBusters source
screen. Of 837 unresolved cases, 24 lack the exact deposited revision.
All 4,110 have an SDF. No current-version substitution was made.

On this machine the first six-worker evidence run took 76.4 seconds.
A one-worker replay took 8.8 seconds with 4,110 hits. The initial comparison
found different CSV column order between newly evaluated and cached JSON.
I fixed the column order and added a regression test. All row values had
matched. These timings exclude acquisition and subsequent grouping.

## Step 6 · Review one representative per group first

Start with the [25 representatives](pocket-unified-first-reviews.csv).
The [full queue](pocket-unified-queue.csv) contains all 613 primary
reviews. Inclusion means that a reviewer must still check experimental
support, correspondence, construct and scope before enrollment.

| First question | All primary reviews | First in group |
|---|---:|---:|
| Standard checks with complete termini and no recorded notes | 29 | 4 |
| Missing positions documented only as tags | 16 | 1 |
| Component role or inventory | 147 | 3 |
| Construct boundaries or mapping | 414 | 17 |
| Other numbering or occupancy notes | 7 | 0 |

[Grouping](../benchmarks/screen_queue.py) uses all 4,110 direct records,
including sensitivity and unresolved cases, plus the previous broad
historical, FoldBench and Astex bridge records. Match existing ligand
instances before adding new edges. Use entry, CCD, sequence, structure,
pocket 50 and ligand 70 labels. Keep the existing conservative decision
when either prior review flagged a link. Include new direct cross-group
links in the 50 to below 70 band as in the [expansion](plinder-expansion.md).
The optional ligand 50 policy uses published components directly.
[Grouping provenance](pocket-unified-grouping.json) records inputs and code.
Run from this checkout with the bench and pocket dependencies, including
the tracked historical Process tables.

There are 94 provisional groups among the direct records. Of the 25 with
a current primary review, one contains 586 of 613 primary records. This
count uses the current four-roster screen. The previous 26-group expansion
result used a different review population. Neither is a split assignment.
A group ID is the smallest connected identifier and can be a historical
or unresolved record. Unresolved identities outside this graph need another
overlap check before any partition is locked.

Within each group sort by configured priority and then system ID. A
construct hold takes precedence when both component and construct questions
remain. The queue keeps both fields. Take one record from every group
before the next pass. First review the four standard representatives and
the one tag-only representative. The other 20 groups require additional
interpretation. The first 25 include 24 PLINDER and one Astex case.
PoseBusters and FoldBench primary rows remain in the full queue.

The local `groups.csv` maps all direct records. The separate `backlog.csv`
contains 13,799 manual metadata holds and 24 unavailable source revisions.
Those holds have not passed the direct checks. Sensitivity and other
blocked records remain in `evidence.csv`. No case-by-case model calls,
GPU, receptor preparation, prediction, enrollment or split changes were
used for this screen.

### Verification

With grouping enabled, the fresh six-worker run took 76.6 seconds and
the single-worker cached run took 15.5 seconds. All ten outputs matched
byte for byte. To verify with the same snapshot and environment, use fresh
output directories and run

```sh
python -m benchmarks.pocket_screen captures/pilot13 --workers 6 --no-cache --output captures/pilot13/unified/final-cold
python -m benchmarks.pocket_screen captures/pilot13 --workers 1
diff -qr captures/pilot13/unified/final-cold captures/pilot13/unified/results
```

Ruff lint and format checks passed. The targeted offline regression
suite passed 625 tests with three integration tests deselected. A separate
Boltz test run passed 24 with two skipped. Those counts overlap.
