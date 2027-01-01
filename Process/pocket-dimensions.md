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

## Step 2 · Quantify the pilot and later split constraints

The [capacity report](pocket-dimensions-capacity.csv) treats each system
as a link from its receptor group to its ligand group. Maximum bipartite
matching counts how many systems could be picked without repeating a
group on either side. It computes a bound only. No reference was
adjudicated or selected. All groups come from the full graph. We also
count the distinct joint groups, which preserve links through intermediate
records even when those records are absent from a proposed panel.

| Review pool | Systems | Maximum with no reused endpoint | Joint groups |
|---|---:|---:|---:|
| Standard | 29 | 15 | 4 |
| Standard and tag-only | 45 | 20 | 5 |
| All primary reviews | 613 | 85 | 25 |
| Outside the largest joint group | 27 | 24 | 24 |
| Standard and tag-only outside that group | 4 | 4 | 4 |

**The proposed development, calibration and locked sample sizes cannot
all be reached under the current grouping rule with this roster.** Only
one split could use any of the 586 cases in the largest group. The two
smallest later splits together need 120 systems. At most 27 primary
reviews remain outside that group, even before assigning a pilot or
checking reference quality. Separate diversity reports expose which
dimensions vary within a split. They do not solve this capacity constraint.

Using even one case from the largest group in the pilot would reserve
that whole group for the pilot. Conversely, there are 21 singleton groups
and three two-member groups outside it. Using 20 singletons would leave
593 reviews but only five joint groups, four of them covering just seven
systems. The CSV reports this best-case remaining row count by subtracting
the sizes of the smallest available groups. A blank indicates too few
groups for one representative per pilot system. The [manifest](../benchmarks/pilot_manifest_v1.json)
requires 20 eligible pilot systems. One per group is a preference where
practical. All members of a joint group must stay together across splits.

```sh
python -m benchmarks.pocket_dimensions captures/pilot13 --report capacity > capacity.csv
cmp capacity.csv Process/pocket-dimensions-capacity.csv
```

All 17 dimension and graph tests passed. The capacity tests include a
case where greedy selection would undercount the maximum and a case
where reserving one system consumes a larger group.

## Step 3 · Check proposed assignments against the entire graph

The [manifest validator](../benchmarks/pilot_manifest.py) checks the
declared labels. It cannot see omitted intermediate records. The new
[offline split check](../benchmarks/pocket_split_check.py) also compares
each assignment with its joint component on the complete frozen graph.
It rejects splitting that component across partitions or counting it as
multiple declared groups within a partition. Further justified merging
is allowed. Include excluded rows in the checks. Check the combined
manifest whenever a split is added or changed.

```sh
python -m benchmarks.pocket_split_check captures/pilot13
python -m benchmarks.pocket_split_check captures/pilot13 --manifest plan.json --mapping ids.csv
```

For a proposed plan, provide a CSV with `system_id,review_system_id`
mapping each runtime ID to one distinct direct source system. Omit it
only when those IDs coincide. Unknown systems need a refreshed graph.
The check relies on the curator's mapping. It cannot determine eligibility
or validate identity from coordinates. This is a separate offline command
and does not run automatically when loading a manifest.

The checked-in empty draft reported `empty_plan` with zero systems.
All 34 focused manifest, feasibility and split tests passed. A synthetic
pair with separate declared labels and a missing intermediate record
was rejected across splits and when counted twice in one split.
