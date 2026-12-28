# Candidate contract v1 fixture

## Synthetic example

The files in this top-level directory are synthetic. The JSON points stand
in for structure bytes and have no biological meaning. These files exercise
record handling only. They do not reproduce any backend format.

Load either fixture with `benchmarks.candidate_replay.load_verified_record`.
The independent request.json supplies the identities for `eligible_candidates`. Artifact URIs
are relative to this directory. Verify exact bytes before parsing. Use LF
line endings to preserve the recorded digests.

The first attempt lacks the requested ligand despite a higher score. The
second matches the declared identities. The third times out. The saved
decision records a selection with unresolved assessment. No runtime policy
or reference labels are included.

## Recorded example

The `recorded/` subdirectory groups separate events under one replay ID.
It is a file-format test. It does not represent a benchmark or a single
production request. Each invocation keeps its own timing and provenance.

- `esmfold.pdb` is an unchanged copy of the local ESMFold v1 demo result.
  The sequence matches the 33-residue example in `modal_app.py`. The file
  retains the original ESM Atlas attribution and license notice. Timing
  measures local replay only. The original invocation seed and cost are
  unknown. The same bytes contain the structure and Cα confidence fractions.
- The failed attempt records a deliberate local validation error from
  `call_boltz` with the demo ligand identifier and missing input metadata.
  The adapter rejected the request before starting a subprocess. The failure
  tests accounting for a call with zero outputs.
- The CIF, JSON confidence summary and three NPZ archives were captured
  together on December 28, 2026 from the project's pinned Boltz build.
  The demo used the existing sample inputs with optional affinity omitted.
  The contract stores the SHA-256 of config.json. Wall time covers only
  the backend subprocess. The JSON contains metrics with different units.
  The token scores are fractions in the pLDDT archive and points in the CIF.
  The token correspondence in the test is specific to this recording.

The native replay verifies the recorded bytes and declared identities. The
synthetic fixture exercises the deliberately higher-scoring incomplete result.
