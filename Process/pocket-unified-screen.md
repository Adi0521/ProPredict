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
