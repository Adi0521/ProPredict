"""Tests for Row C Study 2's domain eligibility screen (step 2.0).

Everything here is pure: no parquet, no PDB files, no network, no weights. The rule and the
stratum assignment are the parts a mistake would silently corrupt — a domain wrongly admitted
or wrongly dropped changes Study 2's primary estimand — so they are tested in isolation from
the IO that feeds them.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmarks.screen_study2_domains import (  # noqa: E402
    MIN_USABLE_DOUBLES,
    NMR,
    OTHER,
    XRAY,
    assign_stratum,
    classify,
    pdb_code_from_dms_id,
)


def _ok(**over):
    """A record that passes every check; tests override one field at a time."""
    base = {
        "dms_id": "AMFR_HUMAN_Tsuboyama_2023_4G3O",
        "pdb_code": "4G3O",
        "wt_length": 47,
        "n_doubles_usable": 1000,
        "method": "X-RAY DIFFRACTION",
        "resolution_angstrom": 1.60,
        "n_models": 1,
        "target_seq_found": True,
        "match_chain_id": "A",
        "match_chain_index": 0,
        "match_n_fragments": 1,
        "match_nonstandard": [],
    }
    base.update(over)
    return base


# ---------------------------------------------------------------------------
# dms_id -> PDB code
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "dms_id,expected",
    [
        ("AMFR_HUMAN_Tsuboyama_2023_4G3O", "4G3O"),
        ("HECD1_HUMAN_Tsuboyama_2023_3DKM", "3DKM"),
        ("UBE4B_HUMAN_Tsuboyama_2023_3L1X", "3L1X"),
        ("POLG_PESV_Tsuboyama_2023_2MXD", "2MXD"),
        ("BBC1_YEAST_Tsuboyama_2023_1tg0", "1TG0"),  # normalised to upper case
    ],
)
def test_pdb_code_read_off_the_id(dms_id, expected):
    assert pdb_code_from_dms_id(dms_id) == expected


@pytest.mark.parametrize("dms_id", ["NO_CODE_HERE", "SOME_ASSAY_Tsuboyama_2023", "X_ABCD"])
def test_pdb_code_absent_is_none(dms_id):
    # A PDB code starts with a digit; a trailing word that does not is not a code.
    assert pdb_code_from_dms_id(dms_id) is None


# ---------------------------------------------------------------------------
# Stratum assignment
# ---------------------------------------------------------------------------
def test_xray_within_cap_is_primary():
    assert assign_stratum("X-RAY DIFFRACTION", 2.60) == (XRAY, [])


def test_xray_over_cap_stays_xray_but_fails():
    stratum, reasons = assign_stratum("X-RAY DIFFRACTION", 2.80)
    assert stratum == XRAY
    assert reasons and "2.80" in reasons[0]


def test_xray_without_resolution_fails():
    stratum, reasons = assign_stratum("X-RAY DIFFRACTION", None)
    assert stratum == XRAY
    assert "no resolution" in reasons[0]


def test_solution_nmr_is_secondary_and_needs_no_resolution():
    assert assign_stratum("SOLUTION NMR", None) == (NMR, [])


def test_powder_diffraction_is_excluded_from_both_strata():
    stratum, reasons = assign_stratum("POWDER DIFFRACTION", 3.00)
    assert stratum == OTHER
    assert reasons


def test_missing_method_is_excluded():
    stratum, reasons = assign_stratum(None, None)
    assert stratum == OTHER
    assert reasons


def test_resolution_cap_is_a_parameter():
    assert assign_stratum("X-RAY DIFFRACTION", 2.60, max_resolution=2.5)[1]
    assert assign_stratum("X-RAY DIFFRACTION", 2.60, max_resolution=2.7)[1] == []


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------
def test_clean_xray_record_is_eligible():
    v = classify(_ok())
    assert v == {"stratum": XRAY, "eligible": True, "reasons": []}


def test_clean_nmr_record_is_eligible_in_its_own_stratum():
    v = classify(_ok(method="SOLUTION NMR", resolution_angstrom=None, n_models=20))
    assert v["eligible"] is True
    assert v["stratum"] == NMR


def test_too_few_doubles_rejected():
    v = classify(_ok(n_doubles_usable=299))
    assert v["eligible"] is False
    assert "299 usable doubles" in v["reasons"][0]


def test_doubles_bar_is_inclusive():
    assert classify(_ok(n_doubles_usable=MIN_USABLE_DOUBLES))["eligible"] is True


def test_length_cap_rejected():
    v = classify(_ok(wt_length=81))
    assert v["eligible"] is False
    assert "length 81" in v["reasons"][0]


def test_length_cap_is_inclusive():
    assert classify(_ok(wt_length=80))["eligible"] is True


def test_target_seq_not_found_rejected():
    v = classify(_ok(target_seq_found=False))
    assert v["eligible"] is False
    assert "target_seq not found" in v["reasons"][0]


def test_gapped_matching_chain_rejected():
    v = classify(_ok(match_n_fragments=3))
    assert v["eligible"] is False
    assert "3 fragments" in v["reasons"][0]


def test_nonstandard_residues_rejected():
    v = classify(_ok(match_nonstandard=["X", "Z"]))
    assert v["eligible"] is False
    assert "nonstandard residues X,Z" in v["reasons"][0]


def test_match_in_a_later_chain_is_rejected_with_the_harness_reason():
    """`trim_pdb_to_dms` reads chain 0. A match elsewhere is a stated harness limitation, and
    must not be silently dropped or silently admitted."""
    v = classify(_ok(match_chain_index=1, match_chain_id="B"))
    assert v["eligible"] is False
    assert "trim_pdb_to_dms reads chain 0" in v["reasons"][0]


def test_every_failed_check_is_reported_not_just_the_first():
    v = classify(_ok(n_doubles_usable=10, wt_length=200, resolution_angstrom=3.5, match_n_fragments=2))
    assert v["eligible"] is False
    assert len(v["reasons"]) == 4


def test_excluded_method_cannot_be_eligible_even_when_otherwise_clean():
    v = classify(_ok(method="POWDER DIFFRACTION", resolution_angstrom=1.0))
    assert v["stratum"] == OTHER
    assert v["eligible"] is False


def test_error_short_circuits_to_a_single_reason():
    v = classify({"error": "fetch failed: HTTPError: 404"})
    assert v["eligible"] is False
    assert v["reasons"] == ["fetch failed: HTTPError: 404"]


def test_uncounted_doubles_is_a_rejection_not_a_pass():
    """A missing count must never read as 'passes the doubles bar'."""
    rec = _ok()
    del rec["n_doubles_usable"]
    v = classify(rec)
    assert v["eligible"] is False
    assert "not counted" in v["reasons"][0]
