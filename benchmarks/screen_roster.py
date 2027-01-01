"""Normalize four frozen rosters and record one disposition per input identity."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from benchmarks.foldbench_queue import read_interfaces
from benchmarks.plinder_queue import _inputs, _taxonomy, _with_revisions
from benchmarks.reference_audit import ARCHIVE_SHA256
from benchmarks.screen_policy import ScreenPolicy


@dataclass(frozen=True)
class Candidate:
    source: str
    source_id: str
    entry_pdb_id: str
    system_id: str
    system_biounit_id: str
    system_protein_chains_asym_id: tuple[str, ...]
    ligand_instance: int
    ligand_asym_id: str
    ligand_ccd_code: str
    ligand_num_heavy_atoms: int
    chain_length: int
    source_mmcif_major_revision: int
    source_mmcif_minor_revision: int
    taxonomy: str


def classify(tables, policy: ScreenPolicy):
    """Apply the same ordered metadata gates before any roster-specific de-duplication."""
    meta, chains, annotations, revisions = tables
    key = "entry_pdb_id"
    if annotations[[key, "system_id"]].isna().any().any():
        raise ValueError("missing release identity")
    if annotations[["system_id", key]].drop_duplicates().system_id.duplicated().any():
        raise ValueError("system belongs to more than one accession")
    entries = meta.set_index(key)
    reason = pd.Series("", index=entries.index)
    protein_only = chains.groupby(key).chain_receptor_type.agg(["first", "nunique", "size"])
    good = protein_only.index[protein_only["first"].eq("protein") & protein_only["nunique"].eq(1)]
    for passed, rejection in (
        (entries.entry_determination_method.str.upper().eq(policy.method), "method"),
        (entries.entry_resolution.between(0, policy.max_resolution, inclusive="right"), "resolution"),
        (entries.entry_oligomeric_state.eq(policy.assembly), "assembly_state"),
        (pd.Series(entries.index.isin(good), index=entries.index), "polymer_type"),
    ):
        reason.loc[reason.eq("") & ~passed.fillna(False)] = rejection
    ledger = annotations.drop_duplicates("system_id").set_index("system_id")[[key]].copy()
    ledger["reason"] = ledger[key].map(reason).fillna("missing_entry_metadata")
    subset = annotations[annotations[key].isin(reason.index[reason.eq("")])].copy()
    grouped = subset.groupby("system_id", sort=False)
    proper = subset.ligand_is_proper.eq(True)
    atoms = subset.ligand_num_heavy_atoms
    invalid_counts = grouped.system_num_ligand_chains.transform("size").ne(subset.system_num_ligand_chains)
    for passed, rejection in (
        (subset.system_receptor_type.eq("protein"), "receptor_type"),
        (subset.system_num_protein_chains.eq(policy.protein_chains), "protein_chain_count"),
        (subset.system_num_covalent_ligands.eq(policy.covalent_ligands), "covalent_ligand"),
        (subset.system_pass_validation_criteria.eq(policy.require_source_validation), "source_validation"),
        (~invalid_counts & subset.ligand_is_proper.notna(), "incomplete_annotations"),
        (grouped.ligand_is_proper.transform("sum").eq(policy.proper_ligands), "proper_ligand_count"),
        (~proper | (atoms.gt(0) & atoms.mod(1).eq(0)), "ligand_size"),
    ):
        bad = subset.loc[~passed.fillna(False), "system_id"]
        ledger.loc[ledger.reason.eq("") & ledger.index.isin(bad), "reason"] = rejection
    selected = subset[proper & subset.system_id.isin(ledger.index[ledger.reason.eq("")])].copy()
    selected["taxonomy"] = selected[key].map(entries.entry_source_taxonomy_ids.map(_taxonomy))
    selected["chain_length"] = selected[key].map(chains.groupby(key).chain_length.first())
    selected["assembly_review"] = selected[key].map(protein_only["size"]).gt(1)
    selected["component_review"] = selected.system_num_ligand_chains.gt(1)
    selected.loc[selected.assembly_review, "chain_length"] = pd.NA
    selected["reason"] = [
        "|".join(
            k
            for k, flag in (
                ("assembly_review", a),
                ("component_review", c),
                ("taxonomy_review", t == "mixed_or_missing"),
            )
            if flag
        )
        for a, c, t in zip(selected.assembly_review, selected.component_review, selected.taxonomy, strict=True)
    ]
    selected = _with_revisions(selected, revisions).set_index("system_id")
    ledger["route"] = "excluded"
    ledger.loc[selected.index, "route"] = selected.reason.map(lambda r: "manual" if r else "direct")
    ledger.loc[selected.index, "reason"] = selected.reason
    return ledger, selected


def named_rosters(root):
    archive = root / "posebusters.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("unexpected benchmark archive")
    with ZipFile(archive) as zipped:
        for source, prefix in (("posebusters", "posebusters_benchmark_set"), ("astex", "astex_diverse_set")):
            for key in zipped.read(prefix + "_ids.txt").decode().splitlines():
                if not re.fullmatch(r"[A-Za-z0-9]{4}_[A-Za-z0-9]+", key):
                    raise ValueError("invalid archive record")
                yield source, key, key[:4].lower(), key[5:].upper(), None
    for row in read_interfaces(root / "sources").itertuples():
        chain = row.native_protein_chain_asym_id
        ligand = row.native_ligand_chain_asym_id
        key = f"{row.pdb_id}:{row.native_chain_id_1}:{row.native_chain_id_2}"
        yield "foldbench", key, row.entry_pdb_id, row.foldbench_ligand_ccd_code, (row.pdb_assembly_id, chain, ligand)


def resolve(options, ccd, interface):
    """Resolve source identity before filtering. Never pick the first passing alternative."""
    matching = [r for r in options if str(r.ligand_ccd_code).upper() == ccd]
    if not matching:
        return "", "ligand_mismatch" if options else "missing_identity"
    if interface:
        assembly, protein, ligand = interface
        matching = [
            r
            for r in matching
            if str(r.system_biounit_id) == assembly
            and list(r.system_protein_chains_asym_id) == [protein]
            and f"{r.ligand_instance}.{r.ligand_asym_id}" == ligand
        ]
        if not matching:
            return "", "interface_mismatch"
    if len(matching) != 1:
        return "", "ambiguous_identity"
    return matching[0].system_id, ""


def roster(root: Path, policy: ScreenPolicy):
    sources = root / "sources"
    ledger, selected = classify(_inputs(sources), policy)
    named = list(named_rosters(root))
    reserved = {row[2] for row in named}
    cols = [
        "entry_pdb_id",
        "system_id",
        "system_biounit_id",
        "system_protein_chains_asym_id",
        "ligand_instance",
        "ligand_asym_id",
        "ligand_ccd_code",
        "ligand_is_proper",
    ]
    data = pd.read_parquet(sources / "annotation_table.parquet", columns=cols)
    by_entry = {k: list(g.itertuples()) for k, g in data[data.entry_pdb_id.isin(reserved)].groupby("entry_pdb_id")}
    direct = data[data.system_id.isin(selected.index[selected.reason.eq("")]) & data.ligand_is_proper.eq(True)]
    identity = direct.set_index("system_id", verify_integrity=True)
    release = ledger.reset_index()
    release["source"] = "plinder"
    release["source_id"] = release.system_id
    overlap = release.entry_pdb_id.isin(reserved)
    release.loc[overlap, "route"] = "reserved"
    release.loc[overlap, "reason"] = "named_accession"
    rows = []
    seen = {}
    for source, key, entry, ccd, interface in named:
        options = by_entry.get(entry, [])
        sid, reason = resolve(options, ccd, interface)
        if reason:
            route = "manual"
            # A new match cannot rescue an accession with no passing release system.
            ids = {r.system_id for r in options}
            if ids and all(ledger.at[i, "route"] == "excluded" for i in ids):
                route = "excluded"
                reason += "|" + "|".join(sorted({ledger.at[i, "reason"] for i in ids}))
        else:
            if ledger.at[sid, "entry_pdb_id"] != entry:
                raise ValueError("conflicting release identity")
            route, reason = ledger.loc[sid, ["route", "reason"]]
            if route == "direct" and str(identity.at[sid, "ligand_ccd_code"]).upper() != ccd:
                route, reason = "manual", "different_proper_ligand"
            elif sid in seen:
                route, reason = "duplicate", seen[sid]
            else:
                seen[sid] = f"{source}:{key}"
        rows.append(dict(source=source, source_id=key, entry_pdb_id=entry, system_id=sid, route=route, reason=reason))
    results = pd.concat([release, pd.DataFrame(rows)], ignore_index=True)
    if results.duplicated(["source", "source_id"]).any():
        raise ValueError("duplicate roster ID")
    candidates = []
    for r in results[results.route.eq("direct")].itertuples():
        s = selected.loc[r.system_id]
        a = identity.loc[r.system_id]
        chains = tuple(a.system_protein_chains_asym_id)
        if len(chains) != 1 or a.entry_pdb_id != r.entry_pdb_id or pd.isna(s.chain_length):
            raise ValueError("invalid direct system")
        candidates.append(
            Candidate(
                r.source,
                r.source_id,
                r.entry_pdb_id,
                r.system_id,
                str(a.system_biounit_id),
                chains,
                int(a.ligand_instance),
                a.ligand_asym_id,
                a.ligand_ccd_code,
                int(s.ligand_num_heavy_atoms),
                int(s.chain_length),
                int(s.source_mmcif_major_revision),
                int(s.source_mmcif_minor_revision),
                s.taxonomy,
            )
        )
    return results, candidates
