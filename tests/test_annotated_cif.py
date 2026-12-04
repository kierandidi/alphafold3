# ruff: noqa: E402 -- skip optional adapter imports when the extra is absent.
"""The CIF adapter runs independently of RFD4 and the inference runner."""

import io
import sys

import numpy as np
import pytest

pytest.importorskip("atomworks")
from atomworks.io import parse
from atomworks.io.config import ParseConfig
from atomworks.io.utils.io_utils import CIFWriteConfig, to_cif_file
from biotite.structure import concatenate
from biotite.structure.info import residue
from biotite.structure.io.pdbx import CIFFile

from alphafold3.common.annotated_cif import annotated_cif_to_input


@pytest.fixture
def annotated_input(tmp_path):
    residues = []
    for index, code in enumerate(("ALA", "GLY", "ALA"), 1):
        atoms = residue(code)
        atoms = atoms[(atoms.element != "H") & (atoms.atom_name != "OXT")]
        atoms.chain_id[:] = "A"
        atoms.res_id[:] = index * 3
        atoms.coord += index * 5
        residues.append(atoms)
    atoms = concatenate(residues)
    selected = (atoms.res_id != 6) & np.isin(atoms.atom_name, ["N", "CA", "C", "O"])
    targets = atoms.coord[selected] + [13, -4, 2]
    (tmp_path / "chain.a3m").write_text(">query\nAGA\n")
    path = tmp_path / "input.cif"
    extra = {
        "msa_paths_by_chain_id": {"A": "chain.a3m"},
        "condition_coordinate_1_atom": {
            "idx0": np.flatnonzero(selected),
            **{f"val{i}": targets[:, i] for i in range(3)},
        },
    }
    to_cif_file(
        atoms,
        path,
        config=CIFWriteConfig(
            id="input", include_entity_categories=True, extra_categories=extra
        ),
    )
    return path, targets


@pytest.mark.parametrize("openbind0", [False, True])
def test_sparse_template_msa_and_seed_reach_native_input(
    annotated_input, tmp_path, openbind0
):
    path, targets = annotated_input
    prepared = tmp_path / "prepared.cif"
    result = annotated_cif_to_input(
        path, rng_seeds=(7,), openbind0=openbind0, prepared_path=prepared
    )
    (chain,) = result.protein_chains
    assert chain.sequence == "AGA"
    assert chain.unpaired_msa == ">query\nAGA\n"
    assert result.rng_seeds == (7,)
    assert list(result.residue_numbering["A"]) == [3, 6, 9]
    (template,) = chain.templates
    assert template.query_to_template_map == {0: 0, 2: 1}
    sites = CIFFile.read(io.StringIO(template.mmcif)).block["atom_site"]
    observed = np.column_stack(
        [sites[f"Cartn_{axis}"].as_array(float) for axis in "xyz"]
    )
    np.testing.assert_allclose(observed, targets, atol=0.001)
    assert prepared.is_file()
    assert "rfproteina" not in sys.modules
    assert "torch" not in sys.modules


def test_invalid_annotation_indices_are_rejected(annotated_input):
    path, _ = annotated_input
    cif = CIFFile.read(path)
    cif.block["condition_coordinate_1_atom"]["idx0"] = [999] * cif.block[
        "condition_coordinate_1_atom"
    ].row_count
    cif.write(path)
    with pytest.raises(ValueError, match="atom indices"):
        annotated_cif_to_input(path)


def test_prepared_snapshot_preserves_unresolved_atoms(annotated_input, tmp_path):
    path, _ = annotated_input
    cif = CIFFile.read(path)
    sites = cif.block["atom_site"]
    missing = sites["auth_seq_id"].as_array(int) == 6
    for axis in "xyz":
        coordinates = sites[f"Cartn_{axis}"].as_array(float)
        coordinates[missing] = np.nan
        sites[f"Cartn_{axis}"] = coordinates
    cif.write(path)
    prepared = tmp_path / "prepared.cif"
    result = annotated_cif_to_input(path, rng_seeds=(7,), prepared_path=prepared)
    atoms = parse(prepared, config=ParseConfig.from_preset("minimal"))["asym_unit"][0]
    assert len(atoms) == sites.row_count
    np.testing.assert_array_equal(atoms.res_id, sites["auth_seq_id"].as_array(int))
    assert np.isnan(atoms.coord[missing]).all()
    assert result.protein_chains[0].sequence == "AA"
    assert list(result.residue_numbering["A"]) == [3, 9]
