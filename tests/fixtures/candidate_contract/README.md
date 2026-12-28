# Candidate contract v1 fixture

All IDs, scores, points and events here are synthetic. The JSON points stand
in for structure bytes and have no biological meaning. These files exercise
record handling only. They do not reproduce any backend format.

Load contract.json with CandidateContract.model_validate_json. The independent
request.json supplies the identities for matching_candidates. Artifact URIs
are relative to this directory. Verify exact bytes before parsing. Use LF
line endings to preserve the recorded digests.

The first attempt lacks the requested ligand despite a higher score. The
second matches the declared identities. The third times out. The saved
decision records a selection with unresolved assessment. No runtime policy
or reference labels are included.
