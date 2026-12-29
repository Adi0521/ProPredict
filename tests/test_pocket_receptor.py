from pathlib import Path

import numpy as np
import pytest

from benchmarks.pocket_receptor import parse_receptor

FIXTURE = Path(__file__).parent / "fixtures" / "candidate_contract" / "recorded" / "input_model_0.cif"
SEQUENCE = "MKTAYIAKQRQISFVKSHFSRQDILDLWQYVQG"


def _candidate_bytes():
    return FIXTURE.read_bytes()


def _protein_pdb():
    candidate = parse_receptor(_candidate_bytes(), candidate=True, chain_id="A", sequence=SEQUENCE)
    return candidate.pdb_block.encode()


def _renumber(pdb: bytes, start: int = 101) -> bytes:
    lines = []
    current = None
    number = start - 1
    for line in pdb.decode().splitlines():
        if line.startswith("ATOM"):
            resid = line[22:27]
            if resid != current:
                current = resid
                number += 1
            line = line[:22] + f"{number:4d} " + line[27:]
        lines.append(line)
    return ("\n".join(lines) + "\n").encode()


def test_loads_recorded_candidate_mmcif_and_extracts_single_ligand():
    result = parse_receptor(_candidate_bytes(), candidate=True, chain_id="A", sequence=SEQUENCE)
    assert result.backbone.shape == (33, 4, 3)
    assert len(result.heavy_atoms) == 33
    assert all(atoms.ndim == 2 and atoms.shape[1] == 3 for atoms in result.heavy_atoms)
    assert len(result.ligand_atoms) == 3
    assert all(name and element and xyz.shape == (3,) for name, element, xyz in result.ligand_atoms)
    assert result.pdb_block.startswith("ATOM")
    assert "HETATM" not in result.pdb_block
    assert np.isfinite(result.backbone).all()


def test_loads_derived_protein_only_pdb_and_accepts_renumbered_chain():
    result = parse_receptor(_renumber(_protein_pdb()), candidate=False, chain_id="A", sequence=SEQUENCE)
    assert result.backbone.shape == (33, 4, 3)
    assert result.ligand_atoms == ()
    assert "HETATM" not in result.pdb_block


@pytest.mark.parametrize(
    "data,candidate,chain_id,sequence",
    [
        (_candidate_bytes(), True, "A", SEQUENCE[:-1]),
        (_candidate_bytes(), False, "A", SEQUENCE),
        (_protein_pdb(), True, "A", SEQUENCE),
        (_protein_pdb(), False, "Z", SEQUENCE),
        (b"", False, "A", SEQUENCE),
        (b"not a structure", False, "A", SEQUENCE),
    ],
)
def test_rejects_bad_sequence_chain_or_candidate_content(data, candidate, chain_id, sequence):
    with pytest.raises(ValueError):
        parse_receptor(data, candidate=candidate, chain_id=chain_id, sequence=sequence)


def test_rejects_noncontiguous_residue_numbering():
    lines = _protein_pdb().decode().splitlines()
    changed = []
    for line in lines:
        if line.startswith("ATOM") and int(line[22:26]) >= 10:
            line = line[:22] + f"{int(line[22:26]) + 2:4d}" + line[26:]
        changed.append(line)
    with pytest.raises(ValueError, match="contiguous"):
        parse_receptor(("\n".join(changed) + "\n").encode(), candidate=False, chain_id="A", sequence=SEQUENCE)


def test_rejects_partial_occupancy_and_alternate_locations():
    pdb_lines = _protein_pdb().decode().splitlines()
    partial = [line[:54] + "  0.50" + line[60:] if line.startswith("ATOM") else line for line in pdb_lines]
    with pytest.raises(ValueError, match="occupancy"):
        parse_receptor(("\n".join(partial) + "\n").encode(), candidate=False, chain_id="A", sequence=SEQUENCE)

    alternate = [line[:16] + "A" + line[17:] if line.startswith("ATOM") else line for line in pdb_lines]
    with pytest.raises(ValueError, match="alternate"):
        parse_receptor(("\n".join(alternate) + "\n").encode(), candidate=False, chain_id="A", sequence=SEQUENCE)


def test_rejects_missing_backbone_atom():
    pdb_lines = [
        line
        for line in _protein_pdb().decode().splitlines()
        if not (line.startswith("ATOM") and line[12:16].strip() == "O" and int(line[22:26]) == 1)
    ]
    with pytest.raises(ValueError, match="backbone"):
        parse_receptor(("\n".join(pdb_lines) + "\n").encode(), candidate=False, chain_id="A", sequence=SEQUENCE)


def test_rejects_additional_protein_chain():
    pdb_lines = _protein_pdb().decode().splitlines()
    second_chain = [line[:21] + "B" + line[22:] for line in pdb_lines if line.startswith("ATOM")]
    with pytest.raises(ValueError, match="single protein chain"):
        parse_receptor(
            ("\n".join(pdb_lines + second_chain) + "\n").encode(), candidate=False, chain_id="A", sequence=SEQUENCE
        )


def test_reference_allows_unpadded_end_record():
    data = _protein_pdb() + b"END\n"
    assert parse_receptor(data, candidate=False, chain_id="A", sequence=SEQUENCE).backbone.shape == (33, 4, 3)


def test_reject_nonfinite_ligand():
    data = _candidate_bytes().replace(b"13.62107", b"nan")
    with pytest.raises(ValueError):
        parse_receptor(data, candidate=True, chain_id="A", sequence=SEQUENCE)
