# ruff: noqa: E402 -- skip optional adapter imports when the extra is absent.
"""The CIF adapter runs independently of RFD4 and the inference runner."""

import datetime
import io
import sys

import numpy as np
import pytest

pytest.importorskip("atomworks")
from atomworks.io import CIFWriteConfig, atom_array_to_file, parse
from atomworks.io.config import ParseConfig
from biotite.structure import BondType, concatenate
from biotite.structure.info import residue
from biotite.structure.io.pdbx import CIFCategory, CIFFile

from alphafold3.common.annotated_cif import annotated_cif_to_input
from alphafold3.common import folding_input
from alphafold3 import structure
from alphafold3.constants import (
    atom_types,
    chemical_components,
    mmcif_names,
    residue_names,
)
from alphafold3.data import templates
from alphafold3.data.featurisation import featurise_input
from alphafold3.model.pipeline import of3_templates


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
    atom_array_to_file(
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
    assert template.query_to_template_map == {0: 0, 2: 2}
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


@pytest.mark.parametrize("openbind0", [False, True])
def test_saved_targets_survive_unresolved_live_atoms(
    annotated_input, tmp_path, openbind0
):
    path, targets = annotated_input
    cif = CIFFile.read(path)
    sites = cif.block["atom_site"]
    missing = sites["label_atom_id"].as_array(str) == "O"
    for axis in "xyz":
        coordinates = sites[f"Cartn_{axis}"].as_array(float)
        coordinates[missing] = np.nan
        sites[f"Cartn_{axis}"] = coordinates
    cif.write(path)
    prepared = tmp_path / "prepared.cif"
    result = annotated_cif_to_input(path, openbind0=openbind0, prepared_path=prepared)
    (chain,) = result.protein_chains
    assert chain.sequence == "AGA"
    (template,) = chain.templates
    template_sites = CIFFile.read(io.StringIO(template.mmcif)).block["atom_site"]
    observed = np.column_stack(
        [template_sites[f"Cartn_{axis}"].as_array(float) for axis in "xyz"]
    )
    np.testing.assert_allclose(observed, targets, atol=0.001)
    features = templates.get_polymer_features(
        chain=structure.from_mmcif(template.mmcif),
        chain_poly_type=mmcif_names.PROTEIN_CHAIN,
        query_sequence_length=3,
        query_to_hit_mapping=template.query_to_template_map,
    )
    native_targets = features["template_all_atom_positions"][
        features["template_all_atom_masks"].astype(bool)
    ]
    np.testing.assert_allclose(native_targets, targets, atol=0.001)
    atoms = parse(prepared, config=ParseConfig.from_preset("minimal"))["asym_unit"][0]
    assert np.isnan(atoms.coord[missing]).all()


def test_target_on_excluded_unresolved_residue_is_rejected(annotated_input):
    path, _ = annotated_input
    cif = CIFFile.read(path)
    sites = cif.block["atom_site"]
    missing = sites["auth_seq_id"].as_array(int) == 3
    for axis in "xyz":
        coordinates = sites[f"Cartn_{axis}"].as_array(float)
        coordinates[missing] = np.nan
        sites[f"Cartn_{axis}"] = coordinates
    cif.write(path)
    with pytest.raises(ValueError, match="unresolved residues"):
        annotated_cif_to_input(path)


@pytest.mark.parametrize("selected_residues", [(3, 6), (6,), (3, 9)])
def test_sparse_template_mask_survives_openbind_alignment(tmp_path, selected_residues):
    residues = []
    for res_id in (3, 6, 9):
        atoms = residue("ALA")
        atoms = atoms[np.isin(atoms.atom_name, ("N", "CA", "C", "CB"))]
        atoms.chain_id[:] = "A"
        atoms.res_id[:] = res_id
        atoms.coord += res_id * 5
        residues.append(atoms)
    atoms = concatenate(residues)
    selected = np.isin(atoms.res_id, selected_residues)
    path = tmp_path / "sparse.cif"
    atom_array_to_file(
        atoms,
        path,
        config=CIFWriteConfig(
            id="sparse",
            include_entity_categories=True,
            extra_categories={
                "condition_coordinate_1_atom": {
                    "idx0": np.flatnonzero(selected),
                    **{f"val{i}": atoms.coord[selected, i] for i in range(3)},
                }
            },
        ),
    )
    fold_input = of3_templates.apply(annotated_cif_to_input(path, openbind0=True))
    (template,) = fold_input.protein_chains[0].templates
    parsed = structure.from_mmcif(template.mmcif)
    features = templates.get_polymer_features(
        chain=parsed,
        chain_poly_type=mmcif_names.PROTEIN_CHAIN,
        query_sequence_length=3,
        query_to_hit_mapping=template.query_to_template_map,
    )
    observed = {}
    for query, slot in zip(*np.where(features["template_all_atom_masks"])):
        observed[((3, 6, 9)[query], atom_types.ATOM37[slot])] = features[
            "template_all_atom_positions"
        ][query, slot]
    expected = {
        (int(r), str(n)): xyz
        for r, n, xyz in zip(
            atoms.res_id[selected], atoms.atom_name[selected], atoms.coord[selected]
        )
    }
    assert observed.keys() == expected.keys()
    for key in expected:
        np.testing.assert_allclose(observed[key], expected[key], atol=0.001)


@pytest.mark.parametrize("with_msa", [False, True])
def test_glycan_linked_asn_keeps_template_identity_and_selection(tmp_path, with_msa):
    residues = []
    for code, chain_id, res_id in (
        ("ALA", "A", 135),
        ("GLY", "A", 136),
        ("VAL", "A", 137),
        ("ALA", "A", 138),
        ("ASN", "A", 143),
        ("NAG", "B", 1),
    ):
        atoms = residue(code)
        atoms = atoms[(atoms.element != "H") & (atoms.atom_name != "OXT")]
        atoms.chain_id[:] = chain_id
        atoms.res_id[:] = res_id
        atoms.coord += len(residues) * 5
        residues.append(atoms)
    atoms = concatenate(residues)
    asn_nd2 = np.flatnonzero((atoms.res_name == "ASN") & (atoms.atom_name == "ND2"))[0]
    nag_c1 = np.flatnonzero((atoms.res_name == "NAG") & (atoms.atom_name == "C1"))[0]
    atoms.bonds.add_bond(asn_nd2, nag_c1, BondType.SINGLE)
    selected = (atoms.chain_id == "A") & (atoms.atom_name != "O")
    targets = atoms.coord[selected] + [13, -4, 2]
    path, prepared = tmp_path / "glycan.cif", tmp_path / "prepared.cif"
    (tmp_path / "chain.a3m").write_text(">query\nAGVAN\n>homolog\nAGVAX\n")
    atom_array_to_file(
        atoms,
        path,
        config=CIFWriteConfig(
            id="glycan",
            include_entity_categories=True,
            extra_categories={
                **({"msa_paths_by_chain_id": {"A": "chain.a3m"}} if with_msa else {}),
                "condition_coordinate_1_atom": {
                    "idx0": np.flatnonzero(selected),
                    **{f"val{i}": targets[:, i] for i in range(3)},
                },
            },
        ),
    )
    result = annotated_cif_to_input(path, openbind0=True, prepared_path=prepared)
    (chain,) = result.protein_chains
    assert list(result.residue_numbering["A"]) == [135, 136, 137, 138, 143]
    assert chain.ptms[0][0].startswith("L:")  # Model atomization is retained.
    assert chain.to_dict()["protein"]["sequence"] == "AGVAN"
    batch = featurise_input(
        result,
        chemical_components.Ccd(user_ccd=result.user_ccd),
        buckets=(256,),
        ref_max_modified_date=datetime.date(2021, 9, 30),
        fix_standalone_glycans=True,
        of3_weights=True,
        openbind0=True,
    )[0]
    selected_tokens = (batch["asym_id"] == 1) & (batch["residue_index"] == 143)
    asn = residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP.index("ASN")
    assert selected_tokens.sum() == 8
    np.testing.assert_array_equal(batch["aatype"][selected_tokens], asn)
    np.testing.assert_array_equal(
        batch["aatype"][(batch["asym_id"] == 1) & (batch["residue_index"] == 135)], 0
    )
    np.testing.assert_array_equal(batch["msa"][0, selected_tokens], asn)
    np.testing.assert_allclose(
        batch["profile"][selected_tokens, asn], 0.5 if with_msa else 1
    )
    if with_msa:
        live = batch["msa_mask"][:, selected_tokens].any(axis=1)
        assert np.any(np.all(batch["msa"][live][:, selected_tokens] == 20, axis=1))
        np.testing.assert_allclose(batch["profile"][selected_tokens, 20], 0.5)
    assert (("A", 143, "ND2"), ("B", 1, "C1")) in result.bonded_atom_pairs
    (template,) = chain.templates
    sites = CIFFile.read(io.StringIO(template.mmcif)).block["atom_site"]
    np.testing.assert_array_equal(
        sites["label_comp_id"].as_array(str), atoms.res_name[selected]
    )
    np.testing.assert_array_equal(
        sites["label_atom_id"].as_array(str), atoms.atom_name[selected]
    )
    observed = np.column_stack(
        [sites[f"Cartn_{axis}"].as_array(float) for axis in "xyz"]
    )
    np.testing.assert_allclose(observed, targets, atol=0.001)
    prepared_sites = CIFFile.read(prepared).block["atom_site"]
    assert "ASN" not in prepared_sites["label_comp_id"].as_array(str)


@pytest.mark.parametrize("numbering", [None, (135, 143), (2, 143)])
@pytest.mark.parametrize("missing_cb", [False, True])
def test_modified_template_uses_residue_ids_without_changing_other_masks(
    numbering, missing_cb
):
    residues = []
    for i, code in enumerate(("ALA", "SEP"), 1):
        atoms = residue(code)
        names = (
            ["N", "CA", "C"] if missing_cb and code == "SEP" else ["N", "CA", "C", "CB"]
        )
        atoms = atoms[np.isin(atoms.atom_name, names)]
        atoms.chain_id[:] = "A"
        atoms.res_id[:] = i
        atoms.coord += i * 5
        atoms.set_annotation("occupancy", np.ones(len(atoms)))
        atoms.set_annotation("b_factor", np.zeros(len(atoms)))
        residues.append(atoms)
    template = folding_input.Template(
        mmcif=atom_array_to_file(
            concatenate(residues), config=CIFWriteConfig(id="modified")
        ),
        query_to_template_map={0: 0, 1: 1},
    )
    fold_input = folding_input.Input(
        name="modified",
        rng_seeds=(1,),
        chains=(
            folding_input.Ligand(id="B", ccd_ids=("NAG",)),
            folding_input.ProteinChain(
                id="A", sequence="AS", ptms=(), templates=(template,)
            ),
        ),
        residue_numbering=None if numbering is None else {"A": numbering},
    )
    r0, r1 = numbering or (1, 2)
    batch = {
        "asym_id": np.array([2, 2, 2, 2, 1, 0]),
        "residue_index": np.array([r0, r1, r1, 99, r1, 0]),
        "template_aatype": np.zeros((2, 6), dtype=np.int32),
        "template_atom_positions": np.full((2, 6, 24, 3), -7, dtype=np.float32),
        "template_atom_mask": np.ones((2, 6, 24), dtype=bool),
    }
    original = {key: value.copy() for key, value in batch.items()}
    of3_templates.unknown_restype_templates(batch, fold_input)
    for key in ("template_aatype", "template_atom_positions", "template_atom_mask"):
        np.testing.assert_array_equal(
            batch[key][0, [0, 3, 4, 5]], original[key][0, [0, 3, 4, 5]]
        )
        np.testing.assert_array_equal(batch[key][1], original[key][1])
        assert batch[key].dtype == original[key].dtype
    for token in (1, 2):  # Every atomized token of the modified residue.
        assert batch["template_aatype"][0, token] == (21 if missing_cb else 20)
        expected_mask = np.zeros(24, dtype=bool)
        if not missing_cb:
            expected_mask[[0, 1, 2, 4]] = True
            for slot, name in zip((0, 1, 2, 4), ("N", "CA", "C", "CB")):
                expected = residues[1].coord[residues[1].atom_name == name][0]
                np.testing.assert_allclose(
                    batch["template_atom_positions"][0, token, slot],
                    expected,
                    atol=0.001,
                )
        np.testing.assert_array_equal(
            batch["template_atom_mask"][0, token], expected_mask
        )
        assert not batch["template_atom_positions"][0, token, ~expected_mask].any()


@pytest.mark.parametrize("openbind0", [False, True])
def test_declared_backbone_bond_survives_numbering_gaps(
    annotated_input, tmp_path, openbind0
):
    path, _ = annotated_input
    cif = CIFFile.read(path)
    cif.block["struct_conn"] = CIFCategory(
        {
            "id": ["bonded_gap"],
            "conn_type_id": ["covale"],
            "pdbx_value_order": ["sing"],
            "ptnr1_label_asym_id": ["A"],
            "ptnr1_label_seq_id": [3],
            "ptnr1_label_comp_id": ["ALA"],
            "ptnr1_label_atom_id": ["C"],
            "ptnr2_label_asym_id": ["A"],
            "ptnr2_label_seq_id": [6],
            "ptnr2_label_comp_id": ["GLY"],
            "ptnr2_label_atom_id": ["N"],
        }
    )
    cif.write(path)
    prepared = tmp_path / "prepared.cif"
    result = annotated_cif_to_input(
        path, rng_seeds=(1,), openbind0=openbind0, prepared_path=prepared
    )
    expected = (("A", 3, "C"), ("A", 6, "N"))
    assert result.bonded_atom_pairs == (expected,)
    assert result.residue_numbering == {"A": (3, 6, 9)}
    # The second numbering gap is genuinely unlinked; do not synthesize its bond.
    config = ParseConfig.from_preset(
        "minimal", add_bond_types_from_struct_conn=("covale", "disulf", "metalc")
    )
    original = parse(path, config=config)["asym_unit"][0]
    loaded = parse(prepared, config=config)["asym_unit"][0]
    assert loaded.bonds.as_set() == original.bonds.as_set()


@pytest.mark.parametrize("openbind0", [False, True])
def test_canonical_inter_chain_bond_reaches_prepared_and_native_inputs(
    tmp_path, openbind0
):
    pieces = []
    for i, chain_id in enumerate(("A", "B")):
        atoms = residue("ALA")
        atoms = atoms[(atoms.element != "H") & (atoms.atom_name != "OXT")]
        atoms.chain_id[:] = chain_id
        atoms.res_id[:] = 1
        atoms.coord += i * 4
        pieces.append(atoms)
    atoms = concatenate(pieces)
    c = np.flatnonzero((atoms.chain_id == "A") & (atoms.atom_name == "C"))[0]
    n = np.flatnonzero((atoms.chain_id == "B") & (atoms.atom_name == "N"))[0]
    atoms.bonds.add_bond(c, n, BondType.SINGLE)
    source = tmp_path / "cross_chain.cif"
    atom_array_to_file(
        atoms, source, config=CIFWriteConfig(include_entity_categories=True)
    )
    cif = CIFFile.read(source)
    cif.block["struct_conn"] = CIFCategory(
        {
            "id": ["cross_chain"],
            "conn_type_id": ["covale"],
            "pdbx_value_order": ["sing"],
            "ptnr1_label_asym_id": ["A"],
            "ptnr1_label_seq_id": [1],
            "ptnr1_label_comp_id": ["ALA"],
            "ptnr1_label_atom_id": ["C"],
            "ptnr2_label_asym_id": ["B"],
            "ptnr2_label_seq_id": [1],
            "ptnr2_label_comp_id": ["ALA"],
            "ptnr2_label_atom_id": ["N"],
        }
    )
    cif.write(source)
    prepared = tmp_path / "prepared.cif"
    result = annotated_cif_to_input(
        source, rng_seeds=(1,), openbind0=openbind0, prepared_path=prepared
    )
    assert result.bonded_atom_pairs == ((("A", 1, "C"), ("B", 1, "N")),)
    config = ParseConfig.from_preset(
        "minimal", add_bond_types_from_struct_conn=("covale", "disulf", "metalc")
    )
    original = parse(source, config=config)["asym_unit"][0]
    loaded = parse(prepared, config=config)["asym_unit"][0]
    assert loaded.bonds.as_set() == original.bonds.as_set()


@pytest.mark.parametrize(
    "polymer,code,expected",
    [
        ("protein", "GLY", "GLY"),
        ("protein", "ARG", "ARG"),
        ("dna", "DC", "DC"),
        ("dna", "C", "C"),
        ("rna", "C", "C"),
        ("rna", "DC", "DC"),
        ("protein", "SEP", "UNK"),
        ("protein", "MSE", "UNK"),
        ("dna", "8OG", "UNK"),
        ("rna", "8OG", "UNK"),
        ("rna", "OMG", "UNK"),
    ],
)
def test_openbind_explicit_canonical_restypes(polymer, code, expected):
    classes = {
        "protein": folding_input.ProteinChain,
        "dna": folding_input.DnaChain,
        "rna": folding_input.RnaChain,
    }
    chain = classes[polymer](
        id="A", sequence="AGA" if polymer == "protein" else "ACA",
        **{"ptms" if polymer == "protein" else "modifications": [(code, 2)]},
    )
    fold_input = folding_input.Input(
        name="canonical_override", chains=[chain], rng_seeds=[1],
        residue_numbering={"A": [3, 6, 9]},
    ).fill_missing_fields()
    batch = featurise_input(
        fold_input, chemical_components.Ccd(), buckets=(64,),
        ref_max_modified_date=datetime.date(2021, 9, 30),
        fix_standalone_glycans=True, of3_weights=True, openbind0=True,
    )[0]
    selected = (batch["asym_id"] == 1) & (batch["residue_index"] == 6)
    assert selected.any()
    np.testing.assert_array_equal(
        batch["aatype"][selected],
        residue_names.POLYMER_TYPES_ORDER_WITH_UNKNOWN_AND_GAP[expected],
    )
