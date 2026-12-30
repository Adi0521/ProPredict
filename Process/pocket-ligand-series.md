# Pair-level ligand series review · Issue #13

December 30, 2026. This retrospective check follows the
[ligand link audit](pocket-ligand-links.md). The question is which
specific links have evidence beyond PLINDER's fingerprint similarity.
No predictions or enrollment decisions enter the review.

## Step 1 · Recover the exact pairs

Use the same archived score files and the same starting groups with
pocket coverage at 50 and ligand similarity at 70. Keep all review tiers.
For each unordered pair of distinct score IDs with score at least 50 and
below 70, retain only record pairs in different starting groups. Assign
P01 through P24 in numeric order of the two score IDs. The identifiers
are local to this snapshot.

The [ledger](pocket-ligand-pairs.csv) contains 47 record pairs involving
53 distinct depositions. They represent 24 score ID pairs and 12 pairs
of starting groups. The group columns are canonical labels and can refer
to other records. The row columns identify the actual endpoints. One
score ID can occur in several records. Count each score ID pair once in
the evidence review.

Rebuild the ledger from the [pinned inputs](pocket-ligand-links.md)
with the bench extra installed.

```sh
python -m benchmarks.ligand_pair_ledger captures/pilot13/sources > pairs.csv
cmp pairs.csv Process/pocket-ligand-pairs.csv
```

## Step 2 · Review evidence outside the similarity graph

The [evidence table](pocket-ligand-evidence.csv) gives one decision,
reason and complete set of PDB accessions per pair. These are provisional
assessments by Codex on December 30, 2026. They concern chemical relatedness
for grouping. Neither membership in a common research program nor suitability
as a reference follows from a chemical relationship.

I checked the names in `_chem_comp`, the deposited structure title and
the citation metadata for all 53 entries in the [archived source files](plinder-review.md).
For sugars I also checked the entity descriptions and available branch
descriptors. The names and citations supply evidence independent of the
fingerprint score. RCSB pages and the corresponding archive files describe
the same deposition. They do not count as independent replications.

Of the 53 entries, 49 listed a DOI in the first citation, with 44 distinct
DOIs. No pair shared a listed first-citation DOI across its two sides.
A missing or different DOI leaves open the possibility of a common series.
This review covers deposit annotations and targeted literature checks.
It is neither a full-text search of every paper nor a second human review.

| Evidence | Pairs | Interpretation |
|---|---|---|
| Documented derivative | P11 | The literature explicitly identifies the derivative relationship. |
| Homolog | P10 | Component names describe the same chemical framework with different alkyl chain lengths. |
| Shared feature | P01–P09, P14, P17–P19, P23–P24 | The shared nucleotide, amino acid, sugar or small functional group alone is insufficient to assign a series. |
| Unresolved | P12, P13, P15, P16, P20, P21, P22 | A specific related core or fragment warrants review. The checked annotations leave common series membership open. |

### Evidence that matters for interpretation

- **P11.** [R75](https://www.rcsb.org/ligand/R75) is benzbromarone.
  The [published discussion of BB3](https://www.mdpi.com/1422-0067/22/19/10368)
  in [1T48](https://www.rcsb.org/structure/1T48) describes it as a
  benzbromarone derivative. Retain this relationship for a conservative
  grouping check even though the papers differ.
- **P10.** The names of [ZWI](https://www.rcsb.org/ligand/ZWI) and
  [NDS](https://www.rcsb.org/ligand/NDS) support a sulfobetaine homolog
  relationship. This is a chemical inference. The two records still need
  a check of the selected ligand's role in the source experiment.
- **P01–P09 and P18–P19.** [Coenzyme A](https://www.rcsb.org/ligand/COA)
  accounts for nine pairs. The other two involve
  [CMP](https://www.rcsb.org/ligand/CMP), which here means cyclic AMP.
  All eleven share adenosine chemistry. Repeated entries do not give
  independent corroboration of a series.
- **P21–P22.** The [SEED1](https://www.rcsb.org/structure/5C85) and
  [SEED6](https://www.rcsb.org/structure/5DYC) records share a study.
  Both comparisons are against the [1P8 fragment](https://www.rcsb.org/structure/4K60)
  from a different study. The shared study is on only one side of the comparisons.
- **P23–P24.** [6ZDL](https://www.rcsb.org/structure/6ZDL) identifies
  GlcIFG. [3VY6](https://www.rcsb.org/structure/3VY6) identifies
  laminaribiose. The three GLC-GLC records describe an alpha-1,4 glucose
  pair. In 9BCG and 9PW7 the protein description includes a maltose-binding
  fusion partner. Verify which construct and ligand the endpoint would
  measure before considering either entry. For P14, also check the role
  of phenylurea separately from the compounds named in the JAK3 studies.

The common-feature category provides no clearance for separate partitions.
A curator should review the seven unresolved pairs before treating any
as independent.
