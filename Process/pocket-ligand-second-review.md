# Blinded second review of ligand pairs · Issue #13

December 30, 2026

## Step 1 · Independent assessment

A separate AI reviewer (GPT-6 Luna) started without conversation history.
It received the [five cases](pocket-ligand-blind-cases.csv) in shuffled
order under letters A–E, a four-category rubric and instructions to use
public sources only. The input initially contained PDB and component IDs.
I supplied the deposited component names for all five cases as a follow-up
to address inconsistent access to individual source pages. I verified
those names against the nine archived entries. The reviewer did not
receive the previous calls, pair numbers, scores, group counts, pilot
target or prediction outcomes. It was instructed to avoid the repository.

The reviewer distinguished a documented derivative relationship, a
homolog differing by repeating units, a generic shared chemical feature,
and an unresolved specific core or fragment. Different papers alone
could not establish independence. The [second calls](pocket-ligand-second-calls.csv)
record the final assessments before reconciliation, with reasons
summarized from the reviewer. This is an independent model assessment
using some of the same public evidence as the first review. A human
curator has not adjudicated these cases.

| Case | Second call | Source records and basis |
|---|---|---|
| A | Shared feature | [5DYC](https://www.rcsb.org/structure/5DYC) and [4K60](https://www.rcsb.org/structure/4K60) have brominated fused lactams with different ring systems. |
| B | Unresolved | [3R1Y](https://www.rcsb.org/structure/3R1Y) and [3FTW](https://www.rcsb.org/structure/3FTW) share a specific pyridinylmethyl aniline arrangement. The 3R1Y citation is listed as pending publication. |
| C | Unresolved | [7VKG](https://www.rcsb.org/structure/7VKG) and [7BDA](https://www.rcsb.org/structure/7BDA) share a benzyloxyacetyl portion. The acid and amide occur in different fragment studies. |
| D | Shared feature | [7KLX](https://www.rcsb.org/structure/7KLX) and [4E3D](https://www.rcsb.org/structure/4E3D) share hydroxybenzoic acid chemistry with different substituents. |
| E | Shared feature | [5C85](https://www.rcsb.org/structure/5C85) and [4K60](https://www.rcsb.org/structure/4K60) again compare a quinoxalinone with an oxindole. |

The second reviewer recommended keeping B and C together with their
respective counterparts pending further evidence. It would allow A,
D and E to remain separate under a strict common-series definition.
Confidence describes the reviewer's assessment of each class.

I corrected one citation during verification. For case B, the
[3FTW deposition](https://www.rcsb.org/structure/3FTW) and its archived
record give [10.1021/jm900259h](https://doi.org/10.1021/jm900259h).
The reviewer supplied a different DOI. The component identity and the
reviewer's unresolved call remain unchanged.

## Step 2 · Reconcile the evidence and replay the counts

**The reconciled assessment leaves 18 groups with primary reviews.**
All five cases originally came from the unresolved category. Two second
calls agreed, and three classified the overlap as a shared feature.
Selection focused on ambiguous cases that affected counts. Agreement
here cannot estimate reliability across the full review queue.

I retained the first and second calls separately. The [reconciliation
key](pocket-ligand-reconciliation.csv) records my assessment after
unblinding. I knew the group counts when resolving disagreements.

| Pair | Case | Second review | Reconciled assessment |
|---|---|---|---|
| P12 | D | Shared feature | Unresolved |
| P16 | B | Unresolved | Unresolved |
| P20 | C | Unresolved | Unresolved |
| P21 | E | Shared feature | Shared feature |
| P22 | A | Shared feature | Shared feature |

- **P12.** I retained uncertainty. The [WOV](https://www.rcsb.org/ligand/WOV)
  and [GTQ](https://www.rcsb.org/ligand/GTQ) names both specify a hydroxyl
  at position 5 and a substituent at position 2 on benzoic acid. The
  identity of that substituent differs. The positional match warrants a
  conservative flag even though the [7KLX study](https://pubmed.ncbi.nlm.nih.gov/34705594/)
  and [4E3D study](https://doi.org/10.1039/c2cc32013d) do not establish
  a derivative relationship. This is the remaining disagreement.
- **P16 and P20.** The specific shared fragments justify keeping both
  links pending provenance evidence. The [AF9](https://pmc.ncbi.nlm.nih.gov/articles/PMC8998803/)
  and [Notum](https://pmc.ncbi.nlm.nih.gov/articles/PMC9264368/) studies
  document different experimental contexts for P20.
- **P21 and P22.** I accepted the second classification. My first review
  gave substantial weight to a brominated fused lactam motif. The
  [quinoxalinone](https://www.rcsb.org/ligand/5GU) and
  [oxindole](https://www.rcsb.org/ligand/1P8) differ in both ring size
  and nitrogen count. The [BRPF1 report](https://pubmed.ncbi.nlm.nih.gov/27167503/)
  relates the two quinoxalinones to each other. I found no corresponding
  link to the [chymase study](https://pubmed.ncbi.nlm.nih.gov/23659209/).
  The common feature remains recorded. These two pairs join the same
  starting groups, so changing both classifications restores one group.

### What this changes for the pilot

The [replay](../benchmarks/ligand_reconciliation.py) checks accession
and component IDs against the first ledger before joining the calls.
It retains the original decisions on the other 19 pairs. Start with
pocket coverage at 50 and ligand similarity at 70. Add each documented
derivative, homolog and unresolved link for the given scenario. Preserve
transitive connections through all review tiers. The counts describe
groups containing primary reviews before any eligibility decisions.

| Scenario | Added direct pairs | Groups with primary reviews |
|---|---:|---:|
| First review | 9 | 17 |
| Substitute all five second calls | 6 | 19 |
| Reconciled assessment | 7 | 18 |
| Keep any link flagged by either review | 9 | 17 |

Reproduce the [counts](pocket-ligand-reconciled-counts.csv) with
`python -m benchmarks.ligand_reconciliation`. The regression test
rebuilds each result directly on the 1,938 original rows. These
comparisons address the 24 reviewed direct links. The [full release
comparison](pocket-ligand-links.md) also includes indirect paths
through other ligand IDs and remains at 12 groups at 50/50.

**Recommendation.** Plan conservatively around 17 groups under the
direct-link comparison. Even the most permissive second reading leaves
a shortfall. If 20 independent groups are required, expand the source
review before selecting a roster. No shared-feature call authorizes a
partition assignment. No cutoff, eligibility rule or enrollment changed.
