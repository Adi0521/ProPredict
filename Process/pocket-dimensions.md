# Measuring diversity and preserving split boundaries · Issue #13

December 31, 2026. The [grouping audit](pocket-group-audit.md) found
that 586 of 613 primary reviews fall in one component. We need a way
to describe the variety within that group and still keep related
records together. This work uses only pre-prediction information.

## Step 1 · Measure each dimension against a defined comparison set

The [study plan](../research_plan/pocket-reliability/ProPredict_Pocket_Reliability_Research_Plan.md#proposed-scale)
asks for separate protein and ligand novelty reporting and grouped
partitions. The [PLINDER study](https://openreview.net/pdf/c196965f12b8e599abc7f2ccf18b9cd1a8ae492a.pdf#page=3)
also distinguishes protein, pocket and ligand generalization and their
intersections. We use the [release labels](https://plinder-org.github.io/plinder/dataset.html)
as overlap proxies. The cutoffs, transitive closure and priority order
are project choices. Neither the labels nor this comparison validate
a biological family definition or establish novelty against model training.

[Compute the components](../benchmarks/pocket_dimensions.py) over the full
4,284-row graph before selecting any subset. Read the [frozen inputs](pocket-unified-grouping.json)
and preserve all historical bridges. The [membership table](pocket-dimensions-members.csv)
uses current system IDs. Its component names are meaningful within a
single column only.

| Dimension | Links retained |
|---|---|
| Protein | Accession, sequence representative, structure representative |
| Pocket | Pocket 50 release component |
| Receptor | Union of protein and pocket links |
| Ligand | Accession, identical component code, ligand 70, all 289 retained record pairs |
| Joint | Union of receptor and ligand links, unchanged from the screening policy |

The [coverage counts](pocket-dimensions-coverage.csv) describe how many
groups intersect each subset. The 613 reviews occupy 286 protein, 125
pocket, 108 receptor and 307 ligand groups. The joint count stays at 25.
Even the largest joint group spans 84 receptor and 280 ligand groups.
Among 29 standard cases there are 15 receptor and 23 ligand groups but
only four joint groups. Including 16 tag-only cases raises these to
20 receptor, 35 ligand and five joint groups. These are marginal counts.
They cannot establish how many distinct combinations can coexist.

For a concrete comparison, use the 601 PLINDER primary reviews as the
reference set. Of the [12 primary cases from other rosters](pocket-dimensions-named.csv),
two have no protein group in that set and seven have no ligand group
in it. All 12 share a pocket group and a joint group with PLINDER.
A false overlap flag means no shared group under the named rule relative
to this set. Membership in the underlying PLINDER release, previous
training exposure and split assignment are separate questions.

From the same checkout, environment and capture as the [unified screen](pocket-unified-screen.md),
reproduce the tables with

```sh
export PYTHONPATH=.venv/pocket-deps
for report in members coverage named
do
  python -m benchmarks.pocket_dimensions captures/pilot13 --report "$report" > "$report.csv"
  cmp "$report.csv" "Process/pocket-dimensions-$report.csv"
done
```
