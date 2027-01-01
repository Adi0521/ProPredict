import csv
from collections import Counter
from pathlib import Path

import pytest

from benchmarks.deposit_audit import Site, compare_receptor

KEY = ("A", 1, "", "ALA", "CA")
PDB = b"ATOM      1  CA  ALA A   1       1.000   2.000   3.000  0.60 20.00           C  \n"


def site(occ, alt, x=1):
    return Site("C", (x, 2, 3), occ, alt)


def test_rounded_occupancy_and_multiple_deposited_positions():
    result = compare_receptor(PDB, {KEY: [site(0.595, "A"), site(0.405, "B", 2)]})
    assert result["multiple_alt"] == result["rounded"] == result["sum_one"] == 1
    assert not result["unverified"]


@pytest.mark.parametrize(
    "sites",
    [
        [],
        [site(0.55, "A")],
        [site(0.6, "A", 2)],
        [site(0.6, "A"), site(0.6, "B")],
        [Site("N", (1, 2, 3), 0.6, "A")],
    ],
)
def test_do_not_force_unmatched_or_ambiguous_sites(sites):
    result = compare_receptor(PDB, {KEY: sites})
    assert result["unverified"] == 1
    assert not result["sum_one"]


def test_chain_alias_only_changes_chain_and_still_checks_position():
    key = ("AAA", *KEY[1:])
    sites = {key: [site(0.6, "")]}
    assert compare_receptor(PDB, sites)["unverified"] == 1
    result = compare_receptor(PDB, sites, chain_alias=("A", "AAA"))
    assert result["no_alt"] == result["chain_alias_atoms"] == 1
    assert compare_receptor(PDB, {key: [site(0.6, "", 10)]}, chain_alias=("A", "AAA"))["unverified"] == 1


def test_occupancy_can_resolve_coincident_site_but_never_changes_total():
    result = compare_receptor(PDB, {KEY: [site(0.6, "A"), site(0.3, "B")]})
    assert result["position_not_unique"] == result["occupancy_disambiguated"] == 1
    assert result["multiple_alt"] == 1 and not result["sum_one"]


def read_csv(name):
    with (Path(__file__).parents[1] / "Process" / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_review_uses_one_first_major_version_per_source_and_balances_counts():
    queue = {r["source_id"]: r for r in read_csv("pocket-reference-audit.csv")}
    results = read_csv("pocket-deposits.csv")
    original = [r for r in results if r["major"] == "1"]
    assert Counter(r["source_id"] for r in original) == Counter(queue.keys())
    assert len(original) == 63 and len(results) == 66
    for r in results:
        assert sum(int(r[k]) for k in ["zero", "no_alt", "single_alt", "multiple_alt", "unverified"]) == int(
            r["partial"]
        )
        assert int(r["sum_one"]) <= int(r["multiple_alt"])
        assert len(r["sha256"]) == 64
    assert all(r["ligand_matched"] == r["ligand_atoms"] for r in original)
    partial = [r for r in original if queue[r["source_id"]]["first_rejection"] == "Incomplete atom occupancy"]
    assert len(partial) == 54
    assert sum(int(r["multiple_alt"]) > 0 for r in partial) == 49
    assert sum(r["partial"] == r["sum_one"] != "0" for r in partial) == 28
    assert sum(int(r["internal_missing"]) > 0 for r in original) == 23
    assert sum(int(r["terminal_missing"]) > 0 for r in original) == 55
