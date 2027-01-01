import pytest

from benchmarks.reference_positions import position_map


def _cif(scheme, sites=None):
    """Build the relevant mmCIF columns; scheme/site rows are dicts."""
    cif = {}
    scheme_fields = ("asym_id", "seq_id", "pdb_strand_id", "pdb_seq_num", "pdb_ins_code", "mon_id")
    for field in scheme_fields:
        cif[f"_pdbx_poly_seq_scheme.{field}"] = [row[field] for row in scheme]
    site_fields = (
        "label_asym_id",
        "label_seq_id",
        "auth_asym_id",
        "auth_seq_id",
        "pdbx_PDB_ins_code",
        "label_comp_id",
        "type_symbol",
        "occupancy",
        "pdbx_PDB_model_num",
    )
    sites = (
        sites
        if sites is not None
        else [
            {
                "label_asym_id": "A",
                "label_seq_id": row["seq_id"],
                "auth_asym_id": row["pdb_strand_id"],
                "auth_seq_id": row["pdb_seq_num"],
                "pdbx_PDB_ins_code": row["pdb_ins_code"],
                "label_comp_id": row["mon_id"],
                "type_symbol": "C",
                "occupancy": "1",
                "pdbx_PDB_model_num": "1",
            }
            for row in scheme
        ]
    )
    for field in site_fields:
        cif[f"_atom_site.{field}"] = [row[field] for row in sites]
    return cif


def _row(seq, auth_seq, residue, ins="?"):
    return {
        "asym_id": "A",
        "seq_id": str(seq),
        "pdb_strand_id": "X",
        "pdb_seq_num": str(auth_seq),
        "pdb_ins_code": ins,
        "mon_id": residue,
    }


def test_preserves_observed_order_insertions_and_author_number_jumps():
    scheme = [_row(1, 10, "ALA"), _row(2, 11, "SER", "A"), _row(3, 11, "GLY", "B"), _row(4, 14, "THR")]

    assert position_map(_cif(scheme)) == (
        (1, "X", 10, "", "ALA"),
        (2, "X", 11, "A", "SER"),
        (3, "X", 11, "B", "GLY"),
        (4, "X", 14, "", "THR"),
    )


def test_allows_missing_terminal_scheme_positions():
    scheme = [_row(1, 8, "ALA"), _row(2, 9, "GLY"), _row(3, 10, "SER"), _row(4, 11, "THR")]
    cif = _cif(scheme)
    for key in list(cif):
        if key.startswith("_atom_site."):
            cif[key] = cif[key][1:3]

    assert position_map(cif) == ((2, "X", 9, "", "GLY"), (3, "X", 10, "", "SER"))


def test_rejects_internal_missing_position():
    scheme = [_row(1, 8, "ALA"), _row(2, 9, "GLY"), _row(3, 10, "SER")]
    cif = _cif(scheme)
    for key in list(cif):
        if key.startswith("_atom_site."):
            cif[key] = [value for i, value in enumerate(cif[key]) if i != 1]

    with pytest.raises(ValueError):
        position_map(cif)


def test_rejects_zero_only_position():
    scheme = [_row(1, 8, "ALA"), _row(2, 9, "GLY")]
    cif = _cif(scheme)
    cif["_atom_site.occupancy"][0] = "0"

    with pytest.raises(ValueError):
        position_map(cif)


def test_rejects_duplicate_author_key():
    scheme = [_row(1, 8, "ALA"), _row(2, 8, "GLY")]

    with pytest.raises(ValueError):
        position_map(_cif(scheme))


@pytest.mark.parametrize("field,value", [("label_comp_id", "VAL"), ("pdbx_PDB_ins_code", "A")])
def test_rejects_residue_or_insertion_mismatch(field, value):
    scheme = [_row(1, 8, "ALA")]
    cif = _cif(scheme)
    cif[f"_atom_site.{field}"][0] = value

    with pytest.raises(ValueError):
        position_map(cif)


def test_rejects_inconsistent_sites_for_one_label_position():
    scheme = [_row(1, 8, "ALA")]
    cif = _cif(scheme)
    for key in list(cif):
        if key.startswith("_atom_site."):
            cif[key].append(cif[key][0])
    cif["_atom_site.auth_seq_id"][1] = "9"

    with pytest.raises(ValueError):
        position_map(cif)


def test_rejects_reversed_observed_order():
    scheme = [_row(1, 8, "ALA"), _row(2, 9, "GLY"), _row(3, 10, "SER")]
    cif = _cif(scheme)
    for key in list(cif):
        if key.startswith("_atom_site."):
            cif[key].reverse()

    with pytest.raises(ValueError):
        position_map(cif)


def test_mapped_reader_preserves_insertion_and_jump_without_relaxing_strict_inputs():
    from benchmarks.pocket_receptor import parse_mapped_reference, parse_receptor

    rows = [_row(1, 8, "GLY"), _row(2, 8, "GLY", "A"), _row(3, 15, "GLY")]
    data = "".join(
        f"ATOM  {4 * i + j:5d} {atom:>4} GLY X{number:4d}{code}   "
        f"{float(i):8.3f}{float(j):8.3f}{0.0:8.3f}  1.00 20.00          {atom[0]:>2}\n"
        for i, (number, code) in enumerate([(8, " "), (8, "A"), (15, " ")])
        for j, atom in enumerate(("N", "CA", "C", "O"), 1)
    ).encode()
    kwargs = dict(deposit=_cif(rows), chain_id="X", sequence="GGG")
    result = parse_mapped_reference(data, **kwargs)
    assert result.backbone[:, 0, 0].tolist() == [0.0, 1.0, 2.0]
    assert "   8A" in result.pdb_block and "  15 " in result.pdb_block
    for candidate in (False, True):
        with pytest.raises(ValueError, match="insertion"):
            parse_receptor(data, candidate=candidate, chain_id="X", sequence="GGG")
    with pytest.raises(ValueError, match="position map"):
        parse_mapped_reference(data.replace(b"   8A", b"   8B"), **kwargs)
    with pytest.raises(ValueError, match="occupancy"):
        parse_mapped_reference(data.replace(b"  1.00 ", b"  0.50 "), **kwargs)
    with pytest.raises(ValueError, match="sequence"):
        parse_mapped_reference(data, deposit=_cif(rows), chain_id="X", sequence="GGA")
