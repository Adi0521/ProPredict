"""Count polymer sequence coverage from an already parsed mmCIF dictionary."""

from __future__ import annotations

import math


def _column(cif: dict, key: str) -> list[str]:
    if key not in cif:
        raise ValueError(f"missing mmCIF field {key}")
    value = cif[key]
    if isinstance(value, str):
        return [value]
    try:
        return list(value)
    except TypeError as exc:
        raise ValueError(f"invalid mmCIF field {key}") from exc


def _index(value: object, field: str) -> int:
    try:
        index = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid sequence index in {field}") from exc
    if str(value).strip() not in {str(index), f"+{index}"} or index < 1:
        raise ValueError(f"invalid sequence index in {field}")
    return index


def coverage(cif: dict) -> dict[str, int]:
    """Return declared, absent, terminal-absent, and zero-only polymer positions.

    Polymer positions come from ``_pdbx_poly_seq_scheme``. Heavy atom observations
    are mapped only through matching ``label_asym_id`` and ``label_seq_id`` values;
    nonpolymer records and hydrogen/deuterium atoms are excluded.
    """
    scheme_chains = _column(cif, "_pdbx_poly_seq_scheme.asym_id")
    scheme_indices = _column(cif, "_pdbx_poly_seq_scheme.seq_id")
    if not scheme_chains or len(scheme_chains) != len(scheme_indices):
        raise ValueError("polymer sequence scheme columns must have matching nonempty lengths")
    chains = {str(chain) for chain in scheme_chains}
    if len(chains) != 1 or next(iter(chains)) in {"", ".", "?"}:
        raise ValueError("coverage requires exactly one unambiguous polymer chain")
    polymer_chain = next(iter(chains))
    declared_order = [_index(value, "_pdbx_poly_seq_scheme.seq_id") for value in scheme_indices]
    if len(set(declared_order)) != len(declared_order):
        raise ValueError("polymer sequence scheme contains duplicate position mappings")
    declared = set(declared_order)
    if declared != set(range(1, len(declared) + 1)):
        raise ValueError("polymer sequence scheme has missing declared indices")

    atom_chains = _column(cif, "_atom_site.label_asym_id")
    atom_indices = _column(cif, "_atom_site.label_seq_id")
    elements = _column(cif, "_atom_site.type_symbol")
    occupancies = _column(cif, "_atom_site.occupancy")
    sizes = {len(atom_chains), len(atom_indices), len(elements), len(occupancies)}
    if len(sizes) != 1:
        raise ValueError("atom-site columns must have matching lengths")

    observations: dict[int, list[float]] = {}
    for chain, seq_id, element, occupancy in zip(atom_chains, atom_indices, elements, occupancies, strict=True):
        if str(seq_id).strip() in {"", ".", "?"}:
            if str(chain) == polymer_chain:
                raise ValueError("polymer atom row is missing its sequence index")
            continue
        if str(element).strip().upper() in {"H", "D"}:
            continue
        if str(chain) != polymer_chain:
            raise ValueError("atom-site rows contain an additional polymer-chain mapping")
        position = _index(seq_id, "_atom_site.label_seq_id")
        if position not in declared:
            raise ValueError("atom-site sequence index has no unique declared position")
        try:
            value = float(occupancy)
        except (TypeError, ValueError) as exc:
            raise ValueError("atom occupancy must be finite and between zero and one") from exc
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("atom occupancy must be finite and between zero and one")
        observations.setdefault(position, []).append(value)

    represented = set(observations)
    zero_only = sum(all(value == 0.0 for value in values) for values in observations.values())
    missing = [position for position in declared_order if position not in represented]
    if represented:
        low, high = min(represented), max(represented)
        internal_missing = sum(low < position < high for position in missing)
    else:
        internal_missing = 0
    return {
        "declared_positions": len(declared_order),
        "internal_missing": int(internal_missing),
        "terminal_missing": len(missing) - int(internal_missing),
        "zero_only": int(zero_only),
    }
