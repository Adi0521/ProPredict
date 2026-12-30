# Proposed reference eligibility policy · Issue #13

**Draft for review, December 29, 2026.** The [deposit audit](pocket-deposits.md)
showed that the strict reader reports a mixture of format restrictions,
uncertain observations and missing evidence. This proposal separates those
decisions before any pilot predictions. The source audit was already known
when these rules were written. No development, calibration or locked outcomes
informed the proposal.

## Step 1 · Decide what evidence permits each use

The [study plan](../research_plan/pocket-reliability/ProPredict_Pocket_Reliability_Research_Plan.md)
requires an independently supported reference for the primary endpoint.
The unit here is a source record. Each record enters one review tier.
No tier automatically establishes eligibility or independence.

| Tier | Review question | Permitted use after review |
|---|---|---|
| Primary review | Can a curator verify a single, complete reference for the measured endpoint? | Primary analysis only after all common checks and primary checks below pass. |
| Sensitivity review | Is the correspondence known but the measurement uncertain? | Separate descriptive analysis of evaluability and ambiguity. Keep out of primary estimates, threshold selection and the 20-system primary target. |
| Unresolved | Is a required observation, identity or mapping missing or inconsistent? | Retain in the screening denominator and publish reasons. No binary correctness label. |

### Apply the following rules in order

Use the processed-file audit and exactly one first-major-version deposit
per source ID. Preserve every issue, even when several rules apply.

1. **Unresolved takes precedence.** Block records with an incomplete
   backbone, unsupported polymer residue, a position represented only by
   zero occupancy, unresolved atom correspondence, unmatched hetero atoms,
   missing or unmatched ligand atoms, or unknown ligand flags. Count a
   coordinate tie as resolved only when occupancy uniquely distinguished
   the position in the deposit audit. Missing source rows, duplicate
   assignments or malformed fields invalidate the comparison.
2. **Sensitivity review takes precedence over primary review.** Flag
   internal unobserved positions, incomplete occupancy in the pocket or
   alignment backbone, any zero-occupancy protein atom, an alternate
   position flagged by the processed reader, partial or alternate ligand
   positions, or an additional non-water component near the pocket.
   Even if alternate occupancies sum to one, a single position can remain
   uncertain. Internal gaps stay here because the absent positions cannot
   be localized from the screening table.
3. **Primary review covers the remaining records.** Flag missing termini,
   author numbering breaks, insertion codes, chain aliases, occupancy
   confined to distant sidechains and additional components outside the
   pocket for explicit follow-up. A reader rejection is retained as a
   separate result. This rule changes no parser behavior.

### Before enrollment

For every tier, verify source revision, scope, construct boundaries,
assembly, ligand identity and local experimental support independently.
Keep the provisional source restrictions and the existing definitions of
the reference pocket and whole-receptor fit. For primary use require
unambiguous correspondence, complete measured atoms, an independently
supported ligand position and evidence that any flagged differences leave
the endpoint interpretable. A missing check stays pending. Ambiguous density
or missing pocket residues preclude a primary label.

Record the source, reviewer, date, supporting evidence, disposition and
reason before inspecting predictions. Resolve related-system groups across
all partitions, including excluded rows. A new disposition requires a dated
amendment. Do not use outcomes to promote records, fill the primary quota
with sensitivity cases or discard failed attempts after enrollment.

### Impact assessment

Compare the fixed historical queue, strict reader passes, each review tier
and both review tiers combined. Use the latter only to describe review
workload. Compare median declared polymer length, median ligand heavy-atom
count, the proportions strictly above the corresponding full-queue medians
and the frequencies of gaps, additional components and pocket occupancy flags.
These comparisons describe selection within an already filtered queue.
No family assignments, prospective prevalence or generalization claim follow.

## Step 2 · Apply the proposal to the historical queue

The [review table](pocket-review-tiers.csv) records all 63 source IDs,
using the same major version convention as the deposit audit. It preserves
the strict reader result separately. Four records reached primary review,
48 reached sensitivity review and 11 remain unresolved. Of the four, only
one passed the current reader. The other three have additional components
and missing terminal positions. The audit cannot determine their relevance
to the measured endpoint. All four still require independent adjudication.

Among the 48 sensitivity records, 40 have incomplete backbone occupancy,
24 have incomplete pocket occupancy and 17 have internal gaps. These
counts overlap. Among the 11 unresolved records the most frequent blocking
reason is an unsupported residue (6). The table contains no enrollment or
model outcomes. Reproduce it from the repository root with
`python -m benchmarks.reference_tiers`.

## Step 3 · Assess representation and feasibility

**The current queue cannot support a 20-system primary pilot under this
proposal.** Even if all four primary reviews succeed and each represents
an independent system, the shortfall is at least 16. Preserve the sensitivity
group separately. There are no enrolled systems.

| Group | Records | Median declared protein length | Above 263 residues | Median ligand heavy atoms | Above 28 heavy atoms |
|---|---:|---:|---:|---:|---:|
| Historical queue | 63 | 263 | 31/63 | 28 | 31/63 |
| Strict reader pass | 1 | 127 | 0/1 | 51 | 1/1 |
| Primary review | 4 | 149 | 0/4 | 29 | 2/4 |
| Sensitivity review | 48 | 259 | 22/48 | 28 | 23/48 |
| Unresolved | 11 | 328 | 9/11 | 32 | 6/11 |

The strict reader pass overlaps primary review. The three tiers partition
the queue. The two cut points are the full-queue medians. They serve only
to describe the mix. Declared length includes unobserved positions.

**Length is the clearest gap.** The four primary-review records range from
127 to 187 residues. Of the 31 records above the queue median, 22 entered
sensitivity review and 9 remained unresolved. Of the 32 at or below the
median, 26 entered sensitivity review and 2 remained unresolved. The
current primary group would leave longer constructs unrepresented.
These descriptive counts cannot establish that length caused the exclusions.
The ligand size medians are similar for the primary group and queue. Four
records are insufficient to establish chemical diversity or broad coverage.

Combining both review tiers would bring the median protein length to 250.5.
It would also combine 24 records with pocket occupancy flags and 17 with
internal gaps with the primary group. Those counts overlap. A more similar
median would obscure different levels of reference uncertainty.

**Recommendation.** Keep the draft provisional. Compare the same measures
on a broader, independently curated source before deciding whether to freeze
it. Document overlap in protein families, pockets and ligand series across
sources before counting independent systems. If a defensible primary panel
remains small, narrow the feasibility claim and report the screening losses.
The existing manifest, scoring rules and split assignments are unchanged.

### Verification

The [mix report](pocket-review-mix.csv) includes the complete comparison,
with counts for components and missing positions. An independent join of
the two original audit tables reproduced the 63 tier assignments and all
six summary groups. From the repository root, compare the review table
first, then compare the summary derived from that table.

```sh
python -m benchmarks.reference_tiers | cmp - Process/pocket-review-tiers.csv
python -m benchmarks.reference_mix | cmp - Process/pocket-review-mix.csv
```

## Step 4 · Compare candidate sources

The [public source report](pocket-source-report.md) compares the additional
coverage available from PLINDER, FoldBench and Astex. It also distinguishes
the 428-record PoseBusters archive used here from the authors' 308-record
final benchmark. The historical counts above remain tied to the archive.

## December 30 amendment · Exact source revisions

For new PLINDER source reviews, use the exact accession and **both**
revision numbers specified by the frozen release. Remove the extra
major-one requirement here. A later major can differ from an earlier
deposit, so never substitute versions, carry over an old atom match or
silently fetch the latest file. Repeat assembly, ligand and coordinate
checks against that revision. The processed PoseBusters comparison keeps
its original first-major convention because those files have a distinct
provenance. Historical tables and their grouping results remain frozen.

In the [original PLINDER queue](plinder-review.csv), 48 of 1,875 systems
were blocked solely by the major-one rule. The [exact revision replay](plinder-pinned-revisions.csv)
moves four into primary review and 29 into sensitivity review. Fifteen
remain unresolved. Replace those 48 rows by system ID when calculating
revised counts. PLINDER now has 215 primary, 1,310 sensitivity and 350
unresolved reviews in the same queue. The 14 missing revisions remain
unresolved. These are source checks, with no new enrolled systems.

Use the [same frozen files](plinder-review.md). Omitting the revision
option reproduces the historical control. Use `--revision-policy pinned`
to regenerate all 1,875 rows under this amendment.

```sh
python -m benchmarks.plinder_review captures/pilot13 --revision-policy pinned-later-only > later.csv
cmp later.csv Process/plinder-pinned-revisions.csv
```

## December 30 amendment · Route by the intended system

Use the [study scope](../research_plan/pocket-reliability/ProPredict_Pocket_Reliability_Research_Plan.md#initial-scientific-scope)
for new screening. Human origin and one protein chain in the entire deposit
were convenience filters in the [original comparison](pocket-source-audit.md).
Neither establishes the composition of the biological assembly. Apply these
changes before viewing any prediction. Keep the original named rosters
separate and retain their prior accession exclusions for comparability.

- **Source review** accepts any single positive source taxonomy ID. Report
  human and other records separately. A taxonomy ID does not verify the
  construct, soluble state, organism identity or experimental relevance.
- **Assembly review** holds monomeric entries with several deposited protein
  chains. Check the selected assembly operation, chain, sequence and ligand
  instance before considering a single-copy representation. Never select
  the first chain or copy its length. A required multimer remains outside
  the present scoring profile.
- **Component review** holds systems with additional ligand chains if the
  annotation row count agrees with the chain count and exactly one ligand
  is marked proper. Verify the roles of every companion. Multiple proper
  ligands stay outside the automated screen.
- **Taxonomy review** holds mixed, missing or invalid IDs. Any hold prevents
  automatic source review, even when several flags coincide.

Continue to require monomeric X-ray entries at greater than zero and at
most 2.5 Å, protein-only polymer chains, one protein chain in the annotated
system, source validation, zero reported covalent ligands and a positive
integer heavy-atom count for the selected proper ligand. Exclude mixed
polymer systems and preserve the existing per-reference quality checks.
The proposed changes do not promote a reader pass to eligibility.

### Effect on PLINDER 2026-09

The [disjoint counts](plinder-review-routes.csv) use system IDs. An accession
can occur in several rows. The direct queue retains all 1,875 original
systems and adds 2,156 other single-taxon systems from 1,940 accessions.
None of the added systems has its exact deposit in the local snapshot.
Keep those reviews pending. Recompute family, pocket and ligand links
including excluded bridges before making any new split or independence claim.

| Manual review reason | Systems |
|---|---:|
| Extra protein chains, no extra ligand chains | 7,269 |
| Extra ligand chains, no extra protein chains | 2,577 |
| Both chain flags | 3,729 |
| Taxonomy alone | 99 |
| Total held | 13,674 |

The first three rows include any overlapping taxonomy flags. These holds
are a separate workload estimate. They never enter the 4,031 direct checks.
For new work use the following commands with the [frozen inputs](plinder-review.md).
The historical commands remain available to reproduce earlier reports.

```sh
python -m benchmarks.plinder_queue captures/pilot13/sources > routes.csv
cmp routes.csv Process/plinder-review-routes.csv
python -m benchmarks.plinder_queue captures/pilot13/sources --systems > routed-systems.csv
python -m benchmarks.plinder_review captures/pilot13 --revised --workers 4 > revised-review.csv
```
