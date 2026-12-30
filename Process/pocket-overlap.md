# Review overlap · Issue #13

December 30, 2026. This is a descriptive feasibility check. No split,
eligibility rule, model threshold or roster changes here.

## Step 1 · Define the comparison before counting groups

Use all 1,875 [PLINDER review systems](plinder-review.csv) and all 63
[historical records](pocket-review-tiers.csv). Count the 211 PLINDER
primary reviews separately from the four historical primary reviews, then
together. Neither tier guarantees eligibility. Other benchmark rosters
were used to exclude duplicate accessions during source screening. They
have no reviewed rows beyond this scope.

Apply the [pilot grouping rule](pocket-pilot.md) to the full review
queue before counting any subset. Sharing any one label in the same
column links two rows. Keep transitive links through sensitivity and
unresolved rows. A blank contributes no evidence in either direction.
The [component helper](../benchmarks/review_groups.py) uses the smallest
row ID as a reproducible group name. This is a label only, with no
preference for that row as a representative.

Use these provisional comparisons based on the September 2026
[PLINDER release](https://cameo3d.org/plinder/PLINDER-2026-09/) and
[cluster definitions](https://plinder-org.github.io/plinder/dataset.html).

- Treat shared PDB accessions and identical ligand component codes as
  links. Use both sequence and structure representative pairs (entry
  and chain) as complementary proxies for protein family.
- Use reciprocal components for pocket coverage (`pocket_qcov`) and
  ligand similarity (`tanimoto_similarity_ecfp4_1024`). Each component
  can connect indirectly through the release graph. Its members need
  not all meet the pairwise cutoff. A pocket coverage link measures
  overlap of mapped positions. A fingerprint link approximates chemical
  relatedness. Neither supplies a curated family or series definition.
- Use 50 for both as a broad initial comparison. Compare 70 and 90
  to measure dependence on the cutoff. Vary one dimension at a time
  as well as both together. Use the same protein and exact links in
  each comparison. These are exploratory release cutoffs, chosen before
  counting groups. No random sampling or outcome-based tuning is used.

Report missing assignments separately. Counts with the observed links
are ceilings on the group count if further links are added. They cannot
establish independence, novelty relative to training, or available sample
size after reference review.
