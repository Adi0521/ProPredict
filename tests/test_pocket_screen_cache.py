import json

import pytest

pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("scipy")
pytest.importorskip("rdkit")
from benchmarks.screen_cache import file_digest, fingerprint, read_cache, write_cache  # noqa: E402


def test_file_digest_and_fingerprint_are_deterministic(tmp_path):
    source = tmp_path / "source.cif"
    assert file_digest(source) is None
    source.write_bytes(b"one")
    first = file_digest(source)
    assert first == file_digest(source)
    assert first != file_digest(tmp_path / "missing")
    assert fingerprint({"b": 2, "a": 1}) == fingerprint({"a": 1, "b": 2})
    source.write_bytes(b"two")
    assert first != file_digest(source)


def test_cache_round_trip_and_changed_content_key_misses(tmp_path):
    source = tmp_path / "source.cif"
    source.write_bytes(b"before")
    key = fingerprint({"source": file_digest(source), "policy": "v1"})
    result = {"route": "review", "count": 3}
    write_cache(tmp_path / "cache", key, result)
    assert read_cache(tmp_path / "cache", key) == result

    source.write_bytes(b"after")
    changed_key = fingerprint({"source": file_digest(source), "policy": "v1"})
    assert changed_key != key
    assert read_cache(tmp_path / "cache", changed_key) is None


def test_missing_corrupt_and_wrong_key_entries_are_cache_misses(tmp_path):
    folder = tmp_path / "cache"
    key = "a" * 64
    assert read_cache(folder, key) is None
    write_cache(folder, key, {"value": 1})
    path = folder / f"{key}.json"
    envelope = json.loads(path.read_text())
    envelope["result"]["value"] = 2
    path.write_text(json.dumps(envelope))
    assert read_cache(folder, key) is None

    other_key = "b" * 64
    path = folder / f"{other_key}.json"
    path.write_text(json.dumps({"key": key, "result": {}, "checksum": "0" * 64}))
    assert read_cache(folder, other_key) is None
    (folder / f"{key}.json").write_text("not-json")
    assert read_cache(folder, key) is None


def test_rejects_unsafe_keys_and_nonfinite_fingerprints(tmp_path):
    with pytest.raises(ValueError):
        write_cache(tmp_path, "../../cache", {})
    with pytest.raises(ValueError):
        fingerprint({"bad": float("nan")})


def test_screen_reuses_only_matching_evidence_and_keeps_column_order(tmp_path, monkeypatch):
    from benchmarks import pocket_screen
    from benchmarks.screen_policy import load_policy
    from benchmarks.screen_roster import Candidate

    calls = []

    def evaluate(*args):
        calls.append(args[0].source_id)
        return {"source_tier": "unresolved", "blocking_reasons": "missing_revision"}

    monkeypatch.setattr(pocket_screen, "evaluate", evaluate)
    row = Candidate(
        "astex", "1ABC_LIG", "1abc", "1abc__1__1.A__1.B", "1", ("1.A",), 1, "B", "LIG", 20, 132, 1, 2, "human"
    )
    options = dict(root=tmp_path, policy=load_policy(), context="inputs", cache=tmp_path / "cache")
    job = (row, None)
    cold, hit = pocket_screen.check(job, **options)
    assert not hit
    warm, hit = pocket_screen.check(job, **options)
    assert hit and list(warm.items()) == list(cold.items())
    folder = tmp_path / "plinder-sdf"
    folder.mkdir()
    (folder / "1abc_B.sdf").write_bytes(b"new evidence")
    assert not pocket_screen.check(job, **options)[1]
    options["context"] = "changed inputs"
    assert not pocket_screen.check(job, **options)[1]
    options["cache"] = None
    assert not pocket_screen.check(job, **options)[1]
    assert len(calls) == 4
