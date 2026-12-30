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
