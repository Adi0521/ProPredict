"""Row C Study 2 — domain eligibility screen (step 2.0).

Study 2 asks whether Row B's model-vs-experiment epistasis association generalizes across
domains, with a random-effects prediction interval as the primary estimand. That estimand is
parameterised by *which* domains enter it, so the eligibility pass is committed as an artifact
**before** any association is computed. See `research_plan/rowC-reliability-generalization.md`.

Three things this does that the two existing screens do not:

  * **Re-derives the candidate pool from the parquet** instead of inheriting
    `screen_backbones.TSUBOYAMA`, a hardcoded list of 45 PDB codes with no recorded
    derivation. Every `Tsuboyama_2023` assay is enumerated, doubles are counted, and the
    survivors are cross-checked against that list — a disagreement is reported, not hidden.
    The `dms_id -> PDB` mapping is read off the ID suffix (Tsuboyama IDs embed the code), so
    there is no hand-maintained table to drift.
  * **Joins data and structure eligibility in one record.** `evaluate_domain` in the epistasis
    harness hard-rejects anything that is not X-ray; Study 2 keeps solution NMR as a separate
    pre-declared stratum, so the method is recorded as a *fact* and the stratum is assigned
    from it.
  * **Looks for `target_seq` in every chain**, not just the first. `trim_pdb_to_dms` reads
    model 0 chain 0; if a domain's DMS sequence sits in a later chain it would fail there for
    a reason that has nothing to do with eligibility. Such a domain is reported as ineligible
    with that stated reason rather than silently dropped.

The rule, as pre-registered:

  * >= 300 usable doubles (both constituent singles present, parseable, in range, WT letter
    matching `target_seq` — all enforced by `load_assay`, reused verbatim);
  * `target_seq` found in a single gap-free chain of standard residues;
  * assay length <= 80;
  * **primary stratum:** X-ray diffraction, resolution <= 2.7 A;
  * **secondary stratum:** solution NMR, model 0;
  * any other method (2O2W is powder diffraction) is excluded from both strata.

Usage:
    python -m benchmarks.screen_study2_domains            # full screen, writes the artifact
    python -m benchmarks.screen_study2_domains --dry-run  # table to stdout, no artifact
"""

import argparse
import json
import os
import re
import sys
import warnings
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmarks._artifacts import guard_overwrite, stamped_path  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))

STANDARD = set("ACDEFGHIKLMNPQRSTVWY")
MIN_USABLE_DOUBLES = 300
MAX_RESOLUTION = 2.7
MAX_LENGTH = 80
ASSAY_PREFIX = "Tsuboyama_2023"

# Strata, pre-declared. Never pooled with each other.
XRAY, NMR, OTHER = "xray", "nmr", "excluded_method"


# ---------------------------------------------------------------------------
# Candidate pool, re-derived from the data
# ---------------------------------------------------------------------------
def pdb_code_from_dms_id(dms_id: str) -> Optional[str]:
    """The trailing PDB code embedded in a Tsuboyama DMS_id, or None if absent.

    Anchored on the preceding 4-digit publication year rather than on the end of the string:
    the bare suffix pattern also matches the year itself, so `..._Tsuboyama_2023` with no code
    would otherwise yield `"2023"` and send the screen fetching a nonexistent entry.
    """
    m = re.search(r"_[0-9]{4}_([0-9][0-9A-Za-z]{3})$", dms_id)
    return m.group(1).upper() if m else None


def derive_candidates(parquet: Optional[str] = None, min_doubles: int = MIN_USABLE_DOUBLES) -> Dict:
    """Enumerate every `Tsuboyama_2023` assay and keep those that *could* clear the doubles bar.

    The prescreen counts **raw** two-substitution rows, which is an upper bound on the usable
    doubles `load_assay` will certify (it drops unparseable, out-of-range, WT-mismatched,
    NaN-scored, duplicated and single-missing rows). Prescreening on an upper bound can only
    ever drop an assay that was going to fail anyway, so no eligible domain is lost — and it
    avoids a full validating load of all 64 assays.
    """
    import pandas as pd

    from benchmarks.benchmark_score_only_epistasis import _PARQUET

    path = parquet or _PARQUET
    df = pd.read_parquet(path, columns=["mutant", "DMS_id", "target_seq"])
    df = df[df.DMS_id.str.contains(ASSAY_PREFIX, regex=False)]
    if df.empty:
        raise RuntimeError(f"no {ASSAY_PREFIX} rows in {path}")

    n_subs = df.mutant.str.count(":") + 1
    doubles = df[n_subs == 2].groupby("DMS_id").size()
    lengths = df.groupby("DMS_id").target_seq.first().str.len()

    pool: List[Dict] = []
    for dms_id in sorted(lengths.index):
        pool.append(
            {
                "dms_id": dms_id,
                "pdb_code": pdb_code_from_dms_id(dms_id),
                "n_doubles_raw": int(doubles.get(dms_id, 0)),
                "wt_length": int(lengths[dms_id]),
            }
        )
    kept = [c for c in pool if c["n_doubles_raw"] >= min_doubles]
    return {
        "parquet_path": path,
        "parquet_bytes": os.path.getsize(path),
        "n_assays_total": len(pool),
        "n_assays_prescreened": len(kept),
        "prescreen_rule": f"raw two-substitution rows >= {min_doubles} (upper bound on usable)",
        "candidates": kept,
        "all_assays": pool,
    }


def crosscheck_hardcoded_pool(candidates: List[Dict]) -> Dict:
    """Compare the re-derived pool against `screen_backbones.TSUBOYAMA`, the inherited list."""
    from benchmarks.screen_backbones import TSUBOYAMA

    derived = {c["pdb_code"] for c in candidates}
    inherited = {c.upper() for c in TSUBOYAMA}
    return {
        "n_derived": len(derived),
        "n_inherited": len(inherited),
        "agrees": derived == inherited,
        "only_in_derived": sorted(derived - inherited),
        "only_in_inherited": sorted(inherited - derived),
    }


# ---------------------------------------------------------------------------
# Structural facts — every chain, not just the first
# ---------------------------------------------------------------------------
def structure_facts(pdb_code: str, target_seq: str) -> Dict:
    """Header method/resolution plus a scan of every model-0 chain for `target_seq`.

    Returns the facts only; the eligibility verdict is `classify`'s job. `match_chain_index`
    is recorded because `trim_pdb_to_dms` reads chain 0 — a match in a later chain is a
    harness limitation to state, not a property of the domain.
    """
    import io

    from Bio.PDB import PDBParser, PPBuilder
    from Bio.PDB.Polypeptide import is_aa

    from benchmarks.benchmark_score_only_epistasis import _fetch_pdb, pdb_metadata

    rec: Dict = {"pdb_code": pdb_code}
    try:
        raw = _fetch_pdb(pdb_code)
    except Exception as exc:  # noqa: BLE001 - any fetch failure is just "unavailable"
        rec["error"] = f"fetch failed: {type(exc).__name__}: {exc}"
        return rec
    rec["pdb_bytes"] = len(raw)
    rec.update(pdb_metadata(raw))

    try:
        struct = PDBParser(QUIET=True).get_structure(pdb_code, io.StringIO(raw))
    except Exception as exc:  # noqa: BLE001
        rec["error"] = f"parse failed: {type(exc).__name__}: {exc}"
        return rec

    model = list(struct)[0]
    chains = [c for c in model if sum(1 for r in c if is_aa(r, standard=False)) >= 20]
    rec["n_protein_chains"] = len(chains)
    rec["match_chain_id"] = None
    rec["match_chain_index"] = None
    rec["match_n_fragments"] = None
    rec["match_chain_aa"] = None
    rec["match_nonstandard"] = None
    rec["target_seq_found"] = False

    for idx, chain in enumerate(chains):
        peptides = PPBuilder().build_peptides(chain)
        if not peptides:
            continue
        chain_aa = sum(1 for r in chain if is_aa(r, standard=False))
        # The rule wants a single gap-free fragment, so the containment test is run against
        # the whole-chain sequence only when there is exactly one; a gapped chain records its
        # fragment count and fails on that.
        seqs = [str(p.get_sequence()) for p in peptides]
        found = any(target_seq in s for s in seqs)
        if found:
            rec["match_chain_id"] = chain.id
            rec["match_chain_index"] = idx
            rec["match_n_fragments"] = len(peptides)
            rec["match_chain_aa"] = chain_aa
            rec["match_nonstandard"] = sorted(set("".join(seqs)) - STANDARD)
            rec["target_seq_found"] = True
            break
    if not rec["target_seq_found"] and chains:
        # Record the first chain's shape anyway, so a rejection is diagnosable.
        peptides = PPBuilder().build_peptides(chains[0])
        rec["first_chain_id"] = chains[0].id
        rec["first_chain_n_fragments"] = len(peptides)
        rec["first_chain_longest_frag"] = max((len(p) for p in peptides), default=0)
    return rec


# ---------------------------------------------------------------------------
# The rule — pure, so it is testable without the parquet or a PDB file
# ---------------------------------------------------------------------------
def assign_stratum(method: Optional[str], resolution: Optional[float], max_resolution: float = MAX_RESOLUTION):
    """(stratum, reasons) from the header method and resolution alone."""
    m = (method or "").upper()
    if "X-RAY" in m:
        if resolution is None:
            return XRAY, [f"method={method} but no resolution in header"]
        if resolution > max_resolution:
            return XRAY, [f"resolution {resolution:.2f} > {max_resolution}"]
        return XRAY, []
    if "NMR" in m:
        return NMR, []
    return OTHER, [f"method={method or '?'} is neither X-ray nor solution NMR"]


def classify(
    facts: Dict,
    *,
    min_doubles: int = MIN_USABLE_DOUBLES,
    max_resolution: float = MAX_RESOLUTION,
    max_length: int = MAX_LENGTH,
) -> Dict:
    """Apply the pre-registered rule to one joined (data + structure) record.

    `facts` carries the data keys (`n_doubles_usable`, `wt_length`) and the structure keys
    returned by `structure_facts`. Returns `{stratum, eligible, reasons}`; every failed check
    contributes a reason, so a record states all of why it was rejected rather than the first
    thing noticed.
    """
    reasons: List[str] = []

    if facts.get("error"):
        return {"stratum": OTHER, "eligible": False, "reasons": [facts["error"]]}

    stratum, method_reasons = assign_stratum(facts.get("method"), facts.get("resolution_angstrom"), max_resolution)
    reasons += method_reasons

    n_doubles = facts.get("n_doubles_usable")
    if n_doubles is None:
        reasons.append("usable doubles not counted")
    elif n_doubles < min_doubles:
        reasons.append(f"only {n_doubles} usable doubles (< {min_doubles})")

    length = facts.get("wt_length")
    if length is not None and length > max_length:
        reasons.append(f"assay length {length} > {max_length}")

    if not facts.get("target_seq_found"):
        reasons.append("target_seq not found in any model-0 protein chain")
    else:
        if facts.get("match_n_fragments") != 1:
            reasons.append(
                f"matching chain {facts.get('match_chain_id')} is {facts.get('match_n_fragments')} fragments"
            )
        if facts.get("match_nonstandard"):
            reasons.append(f"nonstandard residues {','.join(facts['match_nonstandard'])}")
        if facts.get("match_chain_index"):  # truthy == not chain 0
            reasons.append(
                f"target_seq is in chain {facts.get('match_chain_id')} (index "
                f"{facts.get('match_chain_index')}), but trim_pdb_to_dms reads chain 0"
            )

    return {
        "stratum": stratum,
        "eligible": bool(not reasons and stratum in (XRAY, NMR)),
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# Screen
# ---------------------------------------------------------------------------
def screen_domain(candidate: Dict, min_doubles: int, max_resolution: float, max_length: int) -> Dict:
    """One joined eligibility record: data facts, structure facts, stratum, verdict."""
    from benchmarks.benchmark_score_only_epistasis import load_assay

    dms_id = candidate["dms_id"]
    rec: Dict = dict(candidate)
    try:
        assay = load_assay(dms_id)
    except Exception as exc:  # noqa: BLE001 - data availability
        rec.update({"error": f"assay load failed: {type(exc).__name__}: {exc}"})
        rec.update(classify(rec, min_doubles=min_doubles, max_resolution=max_resolution, max_length=max_length))
        return rec

    rec["wt_length"] = assay.meta["wt_length"]
    rec["n_singles_usable"] = assay.meta["n_singles_usable"]
    rec["n_doubles_total"] = assay.meta["n_doubles_total"]
    rec["n_doubles_usable"] = assay.meta["n_doubles_usable"]
    rec["exclusions"] = assay.meta["exclusions"]

    code = rec.get("pdb_code")
    if not code:
        rec["error"] = f"no PDB code in DMS_id {dms_id}"
    else:
        rec.update(structure_facts(code, assay.wt_seq))

    rec.update(classify(rec, min_doubles=min_doubles, max_resolution=max_resolution, max_length=max_length))
    return rec


def run_screen(
    parquet: Optional[str] = None,
    min_doubles: int = MIN_USABLE_DOUBLES,
    max_resolution: float = MAX_RESOLUTION,
    max_length: int = MAX_LENGTH,
    progress: bool = True,
) -> Dict:
    pool = derive_candidates(parquet, min_doubles)
    records: List[Dict] = []
    for i, cand in enumerate(pool["candidates"], start=1):
        if progress:
            print(f"[{i}/{len(pool['candidates'])}] {cand['dms_id']}", flush=True)
        records.append(screen_domain(cand, min_doubles, max_resolution, max_length))

    by_stratum: Dict[str, List[str]] = {XRAY: [], NMR: [], OTHER: []}
    for r in records:
        if r["eligible"]:
            by_stratum[r["stratum"]].append(r["dms_id"])
    return {
        "study": "rowC-study2",
        "step": "2.0 domain eligibility",
        "rule": {
            "min_usable_doubles": min_doubles,
            "max_resolution_angstrom": max_resolution,
            "max_assay_length": max_length,
            "primary_stratum": "X-ray diffraction, resolution <= cap",
            "secondary_stratum": "solution NMR, model 0",
            "single_gap_free_chain_of_standard_residues": True,
        },
        "pool": {k: v for k, v in pool.items() if k != "all_assays"},
        "all_assays": pool["all_assays"],
        "crosscheck_inherited_pool": crosscheck_hardcoded_pool(pool["candidates"]),
        "eligible_by_stratum": {
            "xray": sorted(by_stratum[XRAY]),
            "nmr": sorted(by_stratum[NMR]),
        },
        "n_eligible_xray": len(by_stratum[XRAY]),
        "n_eligible_nmr": len(by_stratum[NMR]),
        "records": records,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def _table(records: List[Dict]) -> List[str]:
    hdr = (
        f"{'dms_id':42} {'pdb':4} {'L':>3} {'dbl':>5} {'method':16} {'res':>5} "
        f"{'mdl':>3} {'chn':>3} {'frg':>3} {'strat':9} {'ok':>3}  why not"
    )
    out = [hdr, "-" * len(hdr)]
    for r in sorted(records, key=lambda r: (not r["eligible"], r["stratum"], r["dms_id"])):
        res = f"{r['resolution_angstrom']:.2f}" if r.get("resolution_angstrom") else "n/a"
        out.append(
            f"{r['dms_id'][:42]:42} {str(r.get('pdb_code') or '?'):4} "
            f"{r.get('wt_length', 0):>3} {r.get('n_doubles_usable', 0):>5} "
            f"{str(r.get('method') or '?')[:16]:16} {res:>5} {r.get('n_models', 0):>3} "
            f"{r.get('n_protein_chains', 0):>3} {str(r.get('match_n_fragments') or '-'):>3} "
            f"{r['stratum']:9} {'yes' if r['eligible'] else 'no':>3}  {'; '.join(r['reasons'])}"
        )
    return out


def render_markdown(result: Dict) -> str:
    cc = result["crosscheck_inherited_pool"]
    lines = [
        "# Row C Study 2 — domain eligibility (step 2.0)",
        "",
        "Committed **before** any association is computed: Study 2's primary estimand is a",
        "random-effects prediction interval over domains, so which domains enter it is part of",
        "the pre-registration, not an analysis choice.",
        "",
        "Harness: `benchmarks/screen_study2_domains.py`. Pre-registration:",
        "`research_plan/rowC-reliability-generalization.md` Study 2.",
        "",
        "## Rule",
        "",
        f"- >= {result['rule']['min_usable_doubles']} usable doubles (both singles present, parseable,",
        "  in range, WT letter matching `target_seq` — enforced by `load_assay`)",
        f"- `target_seq` in a single gap-free chain of standard residues, assay length <= {result['rule']['max_assay_length']}",
        f"- **primary stratum:** X-ray diffraction, resolution <= {result['rule']['max_resolution_angstrom']} A",
        "- **secondary stratum:** solution NMR, model 0 — reported beside the primary, never pooled",
        "- any other method excluded from both strata",
        "",
        "## Candidate pool, re-derived from the parquet",
        "",
        f"- {result['pool']['n_assays_total']} `{ASSAY_PREFIX}` assays in the parquet;",
        f"  **{result['pool']['n_assays_prescreened']}** clear the prescreen ({result['pool']['prescreen_rule']}).",
        f"- Cross-check against the inherited `screen_backbones.TSUBOYAMA` list: "
        f"**{'agrees' if cc['agrees'] else 'DISAGREES'}** "
        f"({cc['n_derived']} derived vs {cc['n_inherited']} inherited).",
    ]
    if not cc["agrees"]:
        lines += [
            f"  - only in derived: {', '.join(cc['only_in_derived']) or '—'}",
            f"  - only in inherited: {', '.join(cc['only_in_inherited']) or '—'}",
        ]
    lines += [
        "",
        "## Result",
        "",
        f"- **X-ray stratum (primary): {result['n_eligible_xray']} domains**",
        f"- **Solution NMR stratum (secondary): {result['n_eligible_nmr']} domains**",
        "",
        "```",
        *_table(result["records"]),
        "```",
        "",
        "## Eligible domains",
        "",
        "**X-ray:**",
        "",
    ]
    for r in sorted(result["records"], key=lambda r: r["dms_id"]):
        if r["eligible"] and r["stratum"] == XRAY:
            res = f"{r['resolution_angstrom']:.2f}" if r.get("resolution_angstrom") else "n/a"
            lines.append(
                f"- `{r['dms_id']}` — {r['pdb_code']}, L={r['wt_length']}, {r['n_doubles_usable']} doubles, {res} A"
            )
    lines += ["", "**Solution NMR:**", ""]
    for r in sorted(result["records"], key=lambda r: r["dms_id"]):
        if r["eligible"] and r["stratum"] == NMR:
            lines.append(
                f"- `{r['dms_id']}` — {r['pdb_code']}, L={r['wt_length']}, "
                f"{r['n_doubles_usable']} doubles, {r.get('n_models', 0)} models"
            )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description="Row C Study 2 step 2.0 — domain eligibility screen")
    ap.add_argument("--min-doubles", type=int, default=MIN_USABLE_DOUBLES)
    ap.add_argument("--max-resolution", type=float, default=MAX_RESOLUTION)
    ap.add_argument("--max-length", type=int, default=MAX_LENGTH)
    ap.add_argument("--parquet", default=None)
    ap.add_argument("--out-dir", default=_HERE)
    ap.add_argument("--dry-run", action="store_true", help="print the table, write no artifact")
    ap.add_argument("--force", action="store_true", help="allow overwriting an existing artifact")
    args = ap.parse_args(argv)

    result = run_screen(
        parquet=args.parquet,
        min_doubles=args.min_doubles,
        max_resolution=args.max_resolution,
        max_length=args.max_length,
    )

    print()
    print("\n".join(_table(result["records"])))
    cc = result["crosscheck_inherited_pool"]
    print()
    print(
        f"pool: {result['pool']['n_assays_prescreened']}/{result['pool']['n_assays_total']} assays prescreened; "
        f"inherited-list cross-check: {'agrees' if cc['agrees'] else 'DISAGREES'}"
    )
    print(f"eligible: X-ray {result['n_eligible_xray']}, solution NMR {result['n_eligible_nmr']}")

    if args.dry_run:
        print("\n--dry-run: no artifact written")
        return 0

    stem = "study2_domain_eligibility"
    params = {"d": args.min_doubles, "res": args.max_resolution, "L": args.max_length}
    json_path = guard_overwrite(stamped_path(args.out_dir, stem, "json", **params), args.force)
    md_path = guard_overwrite(stamped_path(args.out_dir, stem, "md", **params), args.force)
    with open(json_path, "w") as fh:
        json.dump(result, fh, indent=2, sort_keys=True)
    with open(md_path, "w") as fh:
        fh.write(render_markdown(result))
    print(f"\nwrote {json_path}\nwrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
