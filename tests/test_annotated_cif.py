# ruff: noqa: E402 -- skip optional adapter imports when the extra is absent.
"""The CIF adapter runs independently of RFD4 and the inference runner."""

import datetime
import dataclasses
import io
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("atomworks")
from atomworks.constants import STANDARD_AA
from atomworks.io import CIFWriteConfig, atom_array_to_file, parse
from atomworks.io.config import ParseConfig
from atomworks.io.utils.ccd import atom_array_from_ccd_code, custom_ccd_residues
from biotite.structure import BondType, concatenate
from biotite.structure.info import residue
from biotite.structure.io.pdbx import CIFCategory, CIFFile

from alphafold3.common.annotated_cif import (
    annotated_cif_to_input, _build_user_ccd_string, _alias_reference_ccd, explicit_bond_categories,
)
from alphafold3.common import folding_input
from alphafold3 import structure
from alphafold3.constants import (
    atom_types,
    chemical_components,
    mmcif_names,
    residue_names,
)
from alphafold3.data import templates
from alphafold3.data.tools import rdkit_utils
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
    assert result.protein_chains[0].sequence == "AGA"
    assert list(result.residue_numbering["A"]) == [3, 6, 9]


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


def test_target_on_unresolved_residue_keeps_full_query(annotated_input):
    path, _ = annotated_input
    cif = CIFFile.read(path)
    sites = cif.block["atom_site"]
    missing = sites["auth_seq_id"].as_array(int) == 3
    for axis in "xyz":
        coordinates = sites[f"Cartn_{axis}"].as_array(float)
        coordinates[missing] = np.nan
        sites[f"Cartn_{axis}"] = coordinates
    cif.write(path)
    result = annotated_cif_to_input(path)
    (chain,) = result.protein_chains
    assert chain.sequence == "AGA"
    assert chain.templates[0].query_to_template_map == {0: 0, 2: 2}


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
@pytest.mark.parametrize("reverse_chains", [False, True])
def test_glycan_linked_asn_keeps_template_identity_and_selection(tmp_path, with_msa, reverse_chains):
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
    if reverse_chains:
        result = dataclasses.replace(result, chains=tuple(reversed(result.chains)))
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
    selected_tokens = batch["is_protein"].astype(bool) & (batch["residue_index"] == 143)
    asn = residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP.index("ASN")
    assert selected_tokens.sum() == 8
    np.testing.assert_array_equal(batch["aatype"][selected_tokens], asn)
    np.testing.assert_array_equal(
        batch["aatype"][batch["is_protein"].astype(bool) & (batch["residue_index"] == 135)], 0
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
@pytest.mark.parametrize("reverse_input", [False, True])
def test_modified_template_uses_residue_ids_without_changing_other_masks(
    numbering, missing_cb, reverse_input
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
    if reverse_input:
        fold_input = folding_input.Input(
            name=fold_input.name, rng_seeds=fold_input.rng_seeds,
            chains=tuple(reversed(fold_input.chains)), residue_numbering=fold_input.residue_numbering,
        )
    batch = {
        "token_atoms_layout": np.array(SimpleNamespace(chain_id=np.array(["A", "A", "A", "A", "B", ""])[:, None])),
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
    if openbind0:
        from alphafold3.model import features
        batch = featurise_input(result, chemical_components.Ccd(user_ccd=result.user_ccd), buckets=(32,),
            ref_max_modified_date=datetime.date(2021, 9, 30), fix_standalone_glycans=True,
            of3_weights=True, openbind0=True)[0]
        layout = features._unwrap(batch["token_atoms_layout"])
        tokens = [np.flatnonzero(np.any((layout.chain_id == chain) & (layout.atom_name == atom)
                                       & batch["pred_dense_atom_mask"], axis=1)).item()
                  for chain, atom in [("A", "C"), ("B", "N")]]
        valid = batch["tokens_to_ligand_ligand_bonds:gather_mask"].all(axis=1)
        pairs = batch["tokens_to_ligand_ligand_bonds:gather_idxs"][valid]
        assert frozenset(tokens) in {frozenset(pair) for pair in pairs}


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
@pytest.mark.parametrize("preceding_ligand", [False, True])
def test_openbind_explicit_canonical_restypes(polymer, code, expected, preceding_ligand):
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
        name="canonical_override", chains=([folding_input.Ligand(id="B", ccd_ids=("CA",))] if preceding_ligand else []) + [chain], rng_seeds=[1],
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


@pytest.mark.parametrize("reverse_input", [False, True])
def test_openbind_paired_query_follows_chain_identity(reverse_input):
    from alphafold3.model import features

    chains = [
        folding_input.ProteinChain(id="A", sequence="AGA", ptms=(), paired_msa=">query\nAGA\n>paired\nA-A\n"),
        folding_input.ProteinChain(id="B", sequence="SSS", ptms=()),
    ]
    fixed = folding_input.Input(
        name="paired_chain_order", rng_seeds=(1,), chains=chains[::-1] if reverse_input else chains,
    ).fill_missing_fields()
    batch = featurise_input(fixed, chemical_components.Ccd(), buckets=(32,),
        ref_max_modified_date=datetime.date(2021, 9, 30), fix_standalone_glycans=True,
        of3_weights=True, openbind0=True)[0]
    layout = features._unwrap(batch["token_atoms_layout"])
    first, second = layout.chain_id[:, 0] == "A", layout.chain_id[:, 0] == "B"
    assert first.sum() == second.sum() == 3
    np.testing.assert_array_equal(batch["msa"][1, first], batch["msa"][0, first])
    gap = residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP.index(residue_names.GAP)
    np.testing.assert_array_equal(batch["msa"][1, second], gap)


@pytest.mark.parametrize('openbind0', [False, True])
def test_modified_peptide_uses_link_anchor_leaving_atoms(openbind0):
    from alphafold3.model import features

    ccd = chemical_components.Ccd()
    fixed = folding_input.Input(
        name='sidechain_peptide', rng_seeds=(1,),
        chains=[folding_input.ProteinChain(
            id='A', sequence='EDD', ptms=(('IAS', 2),),
            unpaired_msa='', paired_msa='', templates=(),
        )],
        bonded_atom_pairs=((('A', 1, 'C'), ('A', 2, 'N')),
                           (('A', 2, 'CG'), ('A', 3, 'N'))),
    )
    batch = featurise_input(
        fixed, ccd, buckets=(32,),
        ref_max_modified_date=datetime.date(2021, 9, 30),
        fix_standalone_glycans=True, of3_weights=openbind0, openbind0=openbind0,
    )[0]
    layout = features._unwrap(batch['token_atoms_layout'])
    selected = (layout.res_id == 2) & batch['pred_dense_atom_mask']
    assert set(layout.atom_name[selected]) == {'N', 'CA', 'C', 'O', 'OXT', 'CB', 'CG', 'OD1'}


@pytest.mark.parametrize("openbind0", [False, True])
@pytest.mark.parametrize("reaction", ["unlinked", "linked", "neutral_linked"])
@pytest.mark.parametrize("code,carbon,leaving,letter", [("ASN", "CG", "ND2", "N"), ("GLN", "CD", "NE2", "Q")])
def test_reacted_amide_keeps_product_atoms_and_explicit_anchor(tmp_path, openbind0, reaction, code, carbon, leaving, letter):
    from alphafold3.model import features

    lysine = atom_array_from_ccd_code("LYS")
    lysine = lysine[lysine.element != "H"]
    lysine.chain_id[:] = "A"
    lysine.res_id[:] = 1
    amide = atom_array_from_ccd_code(code)
    amide = amide[(amide.element != "H") & (amide.atom_name != leaving)]
    amide.chain_id[:] = "B"
    amide.res_id[:] = 1
    lysine.coord += amide.coord[amide.atom_name == carbon][0] + [1.35, 0, 0] - lysine.coord[lysine.atom_name == "NZ"][0]
    atoms = concatenate([lysine, amide])
    left = np.flatnonzero((atoms.chain_id == "A") & (atoms.atom_name == "NZ")).item()
    right = np.flatnonzero((atoms.chain_id == "B") & (atoms.atom_name == carbon)).item()
    linked = reaction != "unlinked"
    if reaction == "neutral_linked":
        atoms.charge[left] = 0
    if linked:
        atoms.bonds.add_bond(left, right, BondType.SINGLE)
    source = tmp_path / "amide.cif"
    atom_array_to_file(atoms, source, config=CIFWriteConfig(
        include_entity_categories=True, extra_categories=explicit_bond_categories(atoms),
    ))
    inp = annotated_cif_to_input(source, rng_seeds=(1,), openbind0=openbind0)
    assert {c.id: c._sequence for c in inp.protein_chains} == {"A": "K", "B": letter}
    batch = featurise_input(
        inp, chemical_components.Ccd(user_ccd=inp.user_ccd), buckets=(64,),
        ref_max_modified_date=datetime.date(2021, 9, 30), fix_standalone_glycans=True,
        of3_weights=openbind0, openbind0=openbind0,
    )[0]
    layout = features._unwrap(batch["token_atoms_layout"])
    mask = batch["pred_dense_atom_mask"]
    assert (leaving in set(layout.atom_name[(layout.chain_id == "B") & mask])) == (not linked)
    if reaction == "neutral_linked":
        nitrogen = (layout.chain_id == "A") & (layout.atom_name == "NZ") & mask
        assert batch["ref_charge"][nitrogen].tolist() == [0]
    if linked:
        tokens = [np.flatnonzero(np.any((layout.chain_id == c) & (layout.atom_name == name) & mask, axis=1)).item()
                  for c, name in [("A", "NZ"), ("B", carbon)]]
        pairs = batch["tokens_to_ligand_ligand_bonds:gather_idxs"]
        valid = batch["tokens_to_ligand_ligand_bonds:gather_mask"].all(axis=1)
        assert frozenset(tokens) in {frozenset(pair) for pair in pairs[valid]}


@pytest.mark.parametrize("code,anchor", [("HIS", "NE2"), ("LYS", "NZ")])
def test_linked_residue_reference_retains_hydrogens_and_charge(tmp_path, code, anchor):
    protein = atom_array_from_ccd_code(code)
    protein = protein[(protein.element != "H") & (protein.atom_name != "OXT")]
    protein.chain_id[:] = "A"
    protein.res_id[:] = 1
    sugar = atom_array_from_ccd_code("NAG")
    sugar = sugar[(sugar.element != "H") & (sugar.atom_name != "O1")]
    sugar.chain_id[:] = "B"
    sugar.res_id[:] = 1
    atoms = concatenate([protein, sugar])
    left = np.flatnonzero((atoms.chain_id == "A") & (atoms.atom_name == anchor))[0]
    right = np.flatnonzero((atoms.chain_id == "B") & (atoms.atom_name == "C1"))[0]
    atoms.bonds.add_bond(left, right, BondType.SINGLE)
    path = tmp_path / "linked.cif"
    atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True))
    result = annotated_cif_to_input(path, openbind0=True, rng_seeds=(1,))
    (chain,) = result.protein_chains
    alias = chain.ptms[0][0]
    ccd = chemical_components.Ccd(user_ccd=result.user_ccd)
    reference = rdkit_utils.mol_from_ccd_cif(ccd[alias])
    observed = {atom.GetProp("atom_name"): atom for atom in reference.GetAtoms()}
    assert observed.keys() == set(protein.atom_name)
    for name, charge in zip(protein.atom_name, protein.charge, strict=True):
        assert observed[name].GetFormalCharge() == charge
        assert observed[name].GetNumRadicalElectrons() == 0
    assert observed["CA"].HasProp("_CIPCode")
    assert observed["CA"].GetProp("_CIPCode") == "S"
    assert (("A", 1, anchor), ("B", 1, "C1")) in result.bonded_atom_pairs


def test_alias_reference_preserves_authored_heavy_only_ccd():
    template = atom_array_from_ccd_code("ALA")
    template = template[template.element != "H"]
    template.res_name[:] = "ZZZ"
    atoms = template.copy()
    atoms.res_name[:] = "L:0"
    with custom_ccd_residues({"ZZZ": template}):
        original = _build_user_ccd_string(atoms)
        result = _build_user_ccd_string(atoms, {"L:0": "ZZZ"})
    assert result == original
    ccd = chemical_components.Ccd(user_ccd=result)
    assert "H" not in ccd["L:0"]["_chem_comp_atom.type_symbol"]


@pytest.mark.parametrize("openbind0", [False, True])
@pytest.mark.parametrize("second_sugar", ["NAG", "NGA"])
def test_linked_sugar_epimers_keep_distinct_reference_components(tmp_path, openbind0, second_sugar):
    pieces = []
    for code, chain, position in [("ASN", "A", 1), ("ASN", "A", 2), ("NAG", "B", 1), (second_sugar, "C", 1)]:
        atoms = atom_array_from_ccd_code(code)
        atoms = atoms[(atoms.element != "H") & ~np.isin(atoms.atom_name, ["OXT"] if code == "ASN" else ["O1"])]
        atoms.chain_id[:] = chain
        atoms.res_id[:] = position
        pieces.append(atoms)
    atoms = concatenate(pieces)
    for position, chain in [(1, "B"), (2, "C")]:
        left = np.flatnonzero((atoms.chain_id == "A") & (atoms.res_id == position) & (atoms.atom_name == "ND2"))[0]
        right = np.flatnonzero((atoms.chain_id == chain) & (atoms.atom_name == "C1"))[0]
        atoms.bonds.add_bond(left, right, BondType.SINGLE)
    source = tmp_path / "epimers.cif"
    atom_array_to_file(atoms, source, config=CIFWriteConfig(include_entity_categories=True))
    result = annotated_cif_to_input(source, openbind0=openbind0, rng_seeds=(1,))
    codes = {chain.id: chain.ccd_ids[0] for chain in result.ligands}
    assert (codes["B"] == codes["C"]) == (second_sugar == "NAG")
    ccd = chemical_components.Ccd(user_ccd=result.user_ccd)
    for chain, expected in [("B", "S"), ("C", "S" if second_sugar == "NAG" else "R")]:
        mol = rdkit_utils.mol_from_ccd_cif(ccd[codes[chain]])
        center = next(atom for atom in mol.GetAtoms() if atom.GetProp("atom_name") == "C4")
        assert center.GetProp("_CIPCode") == expected


@pytest.mark.parametrize("openbind0", [False, True])
@pytest.mark.parametrize("missing", [None, "CAI", "OAD", "CAC", "OAH"])
def test_authored_reaction_product_reference_caps_declared_link(tmp_path, openbind0, missing):
    product = atom_array_from_ccd_code("4PA")
    carbon = np.flatnonzero(product.atom_name == "CAI")[0]
    oxygen = np.flatnonzero(product.atom_name == "OAD")[0]
    product.bonds.add_bond(carbon, oxygen, BondType.SINGLE)
    product.charge[oxygen] = -1
    protein = atom_array_from_ccd_code("SER")
    protein = protein[(protein.element != "H") & (protein.atom_name != "OXT")]
    protein.chain_id[:] = "A"
    protein.res_id[:] = 1
    ligand = product[product.element != "H"]
    ligand.chain_id[:] = "B"
    ligand.res_id[:] = 1
    atoms = concatenate([protein, ligand])
    left = np.flatnonzero((atoms.chain_id == "A") & (atoms.atom_name == "OG"))[0]
    right = np.flatnonzero((atoms.chain_id == "B") & (atoms.atom_name == "CAI"))[0]
    atoms.bonds.add_bond(left, right, BondType.SINGLE)
    atoms.coord[(atoms.chain_id == "B") & (atoms.atom_name == missing)] = np.nan
    source = tmp_path / "reaction.cif"
    atom_array_to_file(atoms, source, config=CIFWriteConfig(include_entity_categories=True, ccd_entries={"4PA": product}))
    if missing is not None:
        with pytest.raises(ValueError, match="Unresolved local coordinates.*stereochemistry.*4PA:CAI"):
            annotated_cif_to_input(source, openbind0=openbind0, rng_seeds=(1,))
        return
    result = annotated_cif_to_input(source, openbind0=openbind0, rng_seeds=(1,))
    code = result.ligands[0].ccd_ids[0]
    reference = rdkit_utils.mol_from_ccd_cif(chemical_components.Ccd(user_ccd=result.user_ccd)[code])
    observed = {atom.GetProp("atom_name"): atom for atom in reference.GetAtoms()}
    assert observed["CAI"].GetNumRadicalElectrons() == 0
    assert observed["CAI"].GetTotalNumHs() == 1
    assert observed["OAD"].GetFormalCharge() == -1
    assert observed.keys() == set(ligand.atom_name)
    assert (("A", 1, "OG"), ("B", 1, "CAI")) in result.bonded_atom_pairs


@pytest.mark.parametrize("openbind0", [False, True])
@pytest.mark.parametrize("sugar,expected", [("NAG", "R"), ("NDG", "S")])
@pytest.mark.parametrize("new_conformer", [False, True])
@pytest.mark.parametrize("missing", [None, "C6", "all"])
def test_linked_anomer_keeps_reference_stereo_without_predicting_leaving_atoms(
    tmp_path, openbind0, sugar, expected, new_conformer, missing
):
    protein = atom_array_from_ccd_code("ASN")
    protein = protein[(protein.element != "H") & (protein.atom_name != "OXT")]
    protein.chain_id[:] = "A"
    protein.res_id[:] = 1
    ligand = atom_array_from_ccd_code(sugar)
    ligand = ligand[(ligand.element != "H") & (ligand.atom_name != "O1")]
    if new_conformer:
        # A different chair from a linked-sugar ETKDG/UFF fixture, not model output.
        coordinates = {
            'C1': (6.141, -0.178, -0.266),
            'C2': (6.475, 0.557, 1.063),
            'C3': (6.796, -0.431, 2.205),
            'C4': (7.733, -1.567, 1.741),
            'C5': (7.308, -2.171, 0.377),
            'C6': (6.164, -3.204, 0.47),
            'C7': (7.411, 2.742, 0.14),
            'C8': (8.572, 3.666, -0.031),
            'N2': (7.574, 1.518, 0.87),
            'O3': (5.599, -0.967, 2.706),
            'O4': (9.07, -1.122, 1.705),
            'O5': (7.08, -1.185, -0.623),
            'O6': (6.589, -4.356, 1.148),
            'O7': (6.297, 3.043, -0.365),
        }
        ligand.coord = np.array([coordinates[str(name)] for name in ligand.atom_name])
    ligand.chain_id[:] = "B"
    ligand.res_id[:] = 1
    if missing is not None:
        ligand.coord[ligand.atom_name == missing if missing != "all" else np.ones(len(ligand), bool)] = np.nan
    atoms = concatenate([protein, ligand])
    left = np.flatnonzero((atoms.chain_id == "A") & (atoms.atom_name == "ND2"))[0]
    right = np.flatnonzero((atoms.chain_id == "B") & (atoms.atom_name == "C1"))[0]
    atoms.bonds.add_bond(left, right, BondType.SINGLE)
    source = tmp_path / "anomer.cif"
    atom_array_to_file(atoms, source, config=CIFWriteConfig(include_entity_categories=True))
    result = annotated_cif_to_input(source, openbind0=openbind0, rng_seeds=(1,))
    ccd = chemical_components.Ccd(user_ccd=result.user_ccd)
    reference = rdkit_utils.mol_from_ccd_cif(ccd[result.ligands[0].ccd_ids[0]])
    center = next(atom for atom in reference.GetAtoms() if atom.GetProp("atom_name") == "C1")
    assert center.HasProp("_CIPCode") and center.GetProp("_CIPCode") == expected
    assert center.GetTotalNumHs() == 1
    batch = featurise_input(
        result, ccd, buckets=(256,), ref_max_modified_date=datetime.date(2021, 9, 30),
        fix_standalone_glycans=True, of3_weights=openbind0, openbind0=openbind0,
    )[0]
    mask = batch["pred_dense_atom_mask"] & (batch["asym_id"][:, None] == 2)
    observed = {"".join(chr(int(c) + 32) for c in name).strip() for name in batch["ref_atom_name_chars"][mask]}
    assert observed == set(ligand.atom_name)
    assert (("A", 1, "ND2"), ("B", 1, "C1")) in result.bonded_atom_pairs


@pytest.mark.parametrize("contradictory", [False, True])
def test_authored_reference_completion_preserves_observed_stereochemistry(contradictory):
    template = atom_array_from_ccd_code("NAG")
    # A supplied mirrored component is meaningful, unlike silently substituting NAG.
    template.coord[:, 0] *= -1
    atoms = template[(template.element != "H") & (template.atom_name != "O1")].copy()
    atoms.chain_id[:] = "B"
    atoms.res_id[:] = 1
    atoms.res_name[:] = "L:0"
    if contradictory:
        atoms.coord[:, 0] *= -1
    atoms.coord[atoms.atom_name == "C6"] = np.nan
    original = atoms.coord.copy()
    if contradictory:
        with pytest.raises(ValueError, match="Observed local stereochemistry conflicts"):
            _alias_reference_ccd(atoms, template, {("B", 1, "C1"): 1}, authored_reference=True)
    else:
        reference = _alias_reference_ccd(atoms, template, {("B", 1, "C1"): 1}, authored_reference=True)
        mol = rdkit_utils.mol_from_ccd_cif({
            f"_{name}.{key}": column.as_array(str).tolist()
            for name, category in reference.items() for key, column in category.items()
        })
        center = next(atom for atom in mol.GetAtoms() if atom.GetProp("atom_name") == "C5")
        assert center.GetProp("_CIPCode") == "S"
    np.testing.assert_array_equal(atoms.coord, original)


@pytest.mark.parametrize("missing_reference", [False, True])
@pytest.mark.parametrize("missing_observed", [False, True])
def test_unaliased_authored_component_keeps_local_stereo(tmp_path, missing_reference, missing_observed):
    template = atom_array_from_ccd_code("NAG")
    expected = {str(name): str(tag) for name, tag in zip(template.atom_name, template.stereo, strict=True)
                if tag in ("R", "S")}
    code = "X_NAG_REF"
    template.set_annotation("res_name", np.full(len(template), code))
    atoms = template[template.element != "H"].copy()
    atoms.chain_id[:] = "B"
    atoms.res_id[:] = 1
    if missing_reference:
        template.coord[:] = np.nan
    if missing_observed:
        atoms.coord[atoms.atom_name == "C6"] = np.nan
    path = tmp_path / "unaliased.cif"
    atom_array_to_file(atoms, path, config=CIFWriteConfig(
        include_entity_categories=True, ccd_entries={code: template},
    ))
    parsed = parse(path, config=ParseConfig.from_preset(
        "minimal", return_atom_array_plus=True, cif_ccd_on_mismatch="ignore",
    ))["asym_unit"][0]
    assert code in parsed._custom_ccd_registry
    original = parsed.coord.copy()
    if missing_reference and missing_observed:
        with pytest.raises(ValueError, match="Unresolved local coordinates.*stereochemistry"):
            _build_user_ccd_string(parsed)
    else:
        ccd = chemical_components.Ccd(user_ccd=_build_user_ccd_string(parsed))
        mol = rdkit_utils.mol_from_ccd_cif(ccd[code])
        observed = {atom.GetProp("atom_name"): atom.GetProp("_CIPCode") for atom in mol.GetAtoms()
                    if atom.HasProp("_CIPCode")}
        assert observed == expected
    np.testing.assert_array_equal(parsed.coord, original)


def test_incomplete_authored_reference_does_not_invent_missing_geometry():
    template = atom_array_from_ccd_code("NAG")
    template.coord[template.atom_name == "C6"] = np.nan
    atoms = template[(template.element != "H") & (template.atom_name != "O1")].copy()
    atoms.chain_id[:] = "B"
    atoms.res_id[:] = 1
    atoms.res_name[:] = "L:0"
    with pytest.raises(ValueError, match="Unresolved local coordinates.*stereochemistry"):
        _alias_reference_ccd(atoms, template, {("B", 1, "C1"): 1}, authored_reference=True)


@pytest.mark.parametrize("code,missing", [("LYS", "NZ"), ("SER", "OG"), ("THR", "OG1")])
@pytest.mark.parametrize("mirrored", [False, True])
def test_partial_standard_reference_keeps_observed_alpha_stereo(code, missing, mirrored):
    template = atom_array_from_ccd_code(code)
    atoms = template[template.element != "H"].copy()
    atoms.res_name[:] = "L:0"
    if mirrored:
        atoms.coord[:, 0] *= -1
    atoms.coord[atoms.atom_name == missing] = np.nan
    original = atoms.coord.copy()
    if mirrored:
        with pytest.raises(ValueError, match="Observed local stereochemistry conflicts"):
            _alias_reference_ccd(atoms, template, {})
    else:
        reference = _alias_reference_ccd(atoms, template, {})
        mol = rdkit_utils.mol_from_ccd_cif({
            f"_{name}.{key}": column.as_array(str).tolist()
            for name, category in reference.items() for key, column in category.items()
        })
        center = next(atom for atom in mol.GetAtoms() if atom.GetProp("atom_name") == "CA")
        assert center.GetProp("_CIPCode") == "S"
    np.testing.assert_array_equal(atoms.coord, original)


@pytest.mark.parametrize(
    "code,missing,rejected",
    [("LYS", "CA", False), ("LYS", "all", False), ("NAG", "C6", True),
     ("LYS", "NZ", False), ("NAG", "C8", False)],
)
def test_alias_reference_rejects_unresolved_stereocenters(code, missing, rejected):
    template = atom_array_from_ccd_code(code)
    atoms = template[(template.element != "H") & (template.atom_name != "O1")].copy()
    atoms.chain_id[:] = "A"
    atoms.res_id[:] = 1
    atoms.res_name[:] = "L:1"
    atoms.coord[:] = np.nan if missing == "all" else atoms.coord
    atoms.coord[atoms.atom_name == missing] = np.nan
    bonds = {("A", 1, "C1" if code == "NAG" else "NZ"): 1}
    if rejected:
        with pytest.raises(ValueError, match="Unresolved local coordinates.*stereochemistry"):
            _alias_reference_ccd(atoms, template, bonds)
    else:
        reference = _alias_reference_ccd(atoms, template, bonds)
        mol = rdkit_utils.mol_from_ccd_cif({
            f"_{name}.{key}": column.as_array(str).tolist()
            for name, category in reference.items() for key, column in category.items()
        })
        center = next(a for a in mol.GetAtoms() if a.GetProp("atom_name") == ("CA" if code == "LYS" else "C5"))
        assert center.GetProp("_CIPCode") == ("S" if code == "LYS" else "R")


@pytest.mark.parametrize("code", sorted(STANDARD_AA))
@pytest.mark.parametrize("missing", ["CA", "all"])
def test_incomplete_standard_reference_preserves_native_chemistry(code, missing):
    template = atom_array_from_ccd_code(code)
    atoms = template[template.element != "H"].copy()
    atoms.res_name[:] = "L:1"
    expected = _alias_reference_ccd(atoms, template, {})
    atoms.coord[atoms.atom_name == "CA" if missing == "CA" else np.ones(len(atoms), dtype=bool)] = np.nan
    source_coords = atoms.coord.copy()
    actual = _alias_reference_ccd(atoms, template, {})
    np.testing.assert_array_equal(atoms.coord, source_coords)
    for category in ("chem_comp_atom", "chem_comp_bond"):
        for field in expected[category]:
            np.testing.assert_array_equal(
                actual[category][field].as_array(str), expected[category][field].as_array(str)
            )


@pytest.mark.parametrize("code,missing", [
    ("RET", None), ("REA", None), ("FUM", None),
    ("RET", "C6"), ("RET", "C7"), ("RET", "C8"), ("REA", "C6"),
    ("FUM", "C"), ("FUM", "C4"), ("FUM", "C5"), ("FUM", "C6"),
])
def test_alias_reference_rejects_unresolved_double_bond_stereo(code, missing):
    template = atom_array_from_ccd_code(code)
    atoms = template[template.element != "H"].copy()
    atoms.res_name[:] = "L:1"
    if missing is not None:
        assert (atoms.atom_name == missing).any()
        atoms.coord[atoms.atom_name == missing] = np.nan
        with pytest.raises(ValueError, match="Unresolved local coordinates.*stereochemistry"):
            _alias_reference_ccd(atoms, template, {})
    else:
        reference = _alias_reference_ccd(atoms, template, {})
        actual = rdkit_utils.mol_from_ccd_cif({
            f"_{name}.{key}": column.as_array(str).tolist()
            for name, category in reference.items() for key, column in category.items()
        })
        expected = rdkit_utils.mol_from_ccd_cif(chemical_components.Ccd()[code])
        def bond_stereo(mol):
            return {tuple(sorted((bond.GetBeginAtom().GetProp("atom_name"),
                                  bond.GetEndAtom().GetProp("atom_name")))): str(bond.GetStereo())
                    for bond in mol.GetBonds()}
        assert bond_stereo(actual) == bond_stereo(expected)


@pytest.mark.parametrize("openbind0", [False, True])
def test_identical_glycoprotein_copies_share_native_entity(tmp_path, openbind0):
    pieces = []
    for code, chain in [("ASN", "A"), ("NAG", "B"), ("ASN", "C"), ("NAG", "D")]:
        atoms = atom_array_from_ccd_code(code)
        atoms = atoms[(atoms.element != "H") & (atoms.atom_name != ("OXT" if code == "ASN" else "O1"))]
        atoms.chain_id[:] = chain
        atoms.res_id[:] = 1
        atoms.coord += [20 if chain in ("C", "D") else 0, 0, 0]
        pieces.append(atoms)
    atoms = concatenate(pieces)
    for protein, glycan in [("A", "B"), ("C", "D")]:
        left = np.flatnonzero((atoms.chain_id == protein) & (atoms.atom_name == "ND2"))[0]
        right = np.flatnonzero((atoms.chain_id == glycan) & (atoms.atom_name == "C1"))[0]
        atoms.bonds.add_bond(left, right, BondType.SINGLE)
    path = tmp_path / "homomer.cif"
    atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True))
    inp = annotated_cif_to_input(path, openbind0=openbind0, rng_seeds=(1,))
    for protein, glycan in [("A", "B"), ("C", "D")]:
        assert ((protein, 1, "ND2"), (glycan, 1, "C1")) in inp.bonded_atom_pairs
    batch = featurise_input(inp, chemical_components.Ccd(user_ccd=inp.user_ccd), buckets=(128,),
        ref_max_modified_date=datetime.date(2021, 9, 30), fix_standalone_glycans=True,
        of3_weights=openbind0, openbind0=openbind0)[0]
    for asym, symmetry in [(1, 1), (3, 2)]:
        selected = batch["asym_id"] == asym
        assert selected.any()
        np.testing.assert_array_equal(batch["entity_id"][selected], 1)
        np.testing.assert_array_equal(batch["sym_id"][selected], symmetry)


@pytest.mark.parametrize("change", ["none", "translation", "mirror", "charge", "atom_name"])
def test_entity_alias_equivalence_retains_chemical_distinctions(change):
    from alphafold3.cpp import cif_dict
    from alphafold3.model import features

    original = chemical_components.Ccd()["ALA"]
    components = []
    for code in ("L:1", "L:2"):
        data = {key: list(value) for key, value in original.items()}
        data["data_"] = [code]
        for key in ("_chem_comp.id", "_chem_comp_atom.comp_id", "_chem_comp_bond.comp_id"):
            data[key] = [code] * len(data[key])
        if code == "L:2":
            if change in ("translation", "mirror"):
                key = "_chem_comp_atom.pdbx_model_Cartn_x_ideal"
                data[key] = [str(float(x) + 20 if change == "translation" else -float(x)) for x in data[key]]
            elif change == "charge":
                index = data["_chem_comp_atom.atom_id"].index("N")
                data["_chem_comp_atom.charge"][index] = "1"
            elif change == "atom_name":
                for key in ("_chem_comp_atom.atom_id", "_chem_comp_bond.atom_id_1", "_chem_comp_bond.atom_id_2"):
                    data[key] = ["CX" if name == "CB" else name for name in data[key]]
        components.append(cif_dict.CifDict(data).to_string())
    ccd = chemical_components.Ccd(user_ccd="\n".join(components))
    aliases = features.equivalent_residue_aliases((("L:1", "ALA"), ("L:2", "ALA")), ccd)
    assert (aliases["L:1"] == aliases["L:2"]) == (change in ("none", "translation"))


@pytest.mark.parametrize("openbind0", [False, True])
@pytest.mark.parametrize("missing", [3, 6, 9])
def test_unresolved_residue_preserves_sequence_msa_and_template_indices(annotated_input, openbind0, missing):
    path, _ = annotated_input
    cif = CIFFile.read(path)
    sites = cif.block["atom_site"]
    mask = sites["auth_seq_id"].as_array(int) == missing
    for axis in "xyz":
        values = sites[f"Cartn_{axis}"].as_array(float)
        values[mask] = np.nan
        sites[f"Cartn_{axis}"] = values
    cif.write(path)
    result = annotated_cif_to_input(path, openbind0=openbind0, rng_seeds=(1,))
    (chain,) = result.protein_chains
    assert chain.sequence == "AGA"
    assert chain.unpaired_msa == ">query\nAGA\n"
    assert list(result.residue_numbering["A"]) == [3, 6, 9]
    assert chain.templates[0].query_to_template_map == {0: 0, 2: 2}
    batch = featurise_input(result, chemical_components.Ccd(user_ccd=result.user_ccd), buckets=(32,),
        ref_max_modified_date=datetime.date(2021, 9, 30), fix_standalone_glycans=True,
        of3_weights=openbind0, openbind0=openbind0)[0]
    assert int(batch["pred_dense_atom_mask"].sum()) == (14 if openbind0 else 15)


def test_fully_unresolved_input_rejects_before_native_conversion(annotated_input):
    path, _ = annotated_input
    cif = CIFFile.read(path)
    for axis in "xyz":
        cif.block["atom_site"][f"Cartn_{axis}"] = np.full(cif.block["atom_site"].row_count, np.nan)
    cif.write(path)
    with pytest.raises(ValueError, match="fully unresolved"):
        annotated_cif_to_input(path)


@pytest.mark.parametrize("openbind0", [False, True])
@pytest.mark.parametrize("numbering", [(1, 2), (3, 9)])
@pytest.mark.parametrize("missing_index", [0, 1])
def test_unresolved_disulfide_endpoint_keeps_declared_links(tmp_path, openbind0, numbering, missing_index):
    pieces = []
    for position in numbering:
        atoms = residue("CYS")
        atoms = atoms[(atoms.element != "H") & (atoms.atom_name != "OXT")]
        atoms.chain_id[:] = "A"
        atoms.res_id[:] = position
        if position == numbering[missing_index]:
            atoms.coord[:] = np.nan
        pieces.append(atoms)
    atoms = concatenate(pieces)
    sulphurs = np.flatnonzero(atoms.atom_name == "SG")
    atoms.bonds.add_bond(*sulphurs, BondType.SINGLE)
    carbon = np.flatnonzero((atoms.res_id == numbering[0]) & (atoms.atom_name == "C"))[0]
    nitrogen = np.flatnonzero((atoms.res_id == numbering[1]) & (atoms.atom_name == "N"))[0]
    atoms.bonds.add_bond(carbon, nitrogen, BondType.SINGLE)
    path = tmp_path / "disulfide.cif"
    atom_array_to_file(atoms, path, config=CIFWriteConfig(
        include_entity_categories=True, extra_categories=explicit_bond_categories(atoms)))
    result = annotated_cif_to_input(path, openbind0=openbind0, rng_seeds=(1,))
    assert result.protein_chains[0]._sequence == "CC"
    assert (("A", numbering[0], "SG"), ("A", numbering[1], "SG")) in result.bonded_atom_pairs
    assert (("A", numbering[0], "C"), ("A", numbering[1], "N")) in result.bonded_atom_pairs
    restored = folding_input.Input.from_json(result.to_json())
    assert (("A", 1, "SG"), ("A", 2, "SG")) in restored.bonded_atom_pairs
    batch = featurise_input(result, chemical_components.Ccd(user_ccd=result.user_ccd), buckets=(32,),
        ref_max_modified_date=datetime.date(2021, 9, 30), fix_standalone_glycans=True,
        of3_weights=openbind0, openbind0=openbind0)[0]
    assert int(batch["pred_dense_atom_mask"].sum()) == (12 if openbind0 else 13)
    if openbind0:
        from alphafold3.model import features
        layout = features._unwrap(batch["token_atoms_layout"])
        sulfur_tokens = np.flatnonzero(layout.atom_name[:, 0] == "SG")
        assert len(sulfur_tokens) == 2
        valid = batch["tokens_to_ligand_ligand_bonds:gather_mask"].all(axis=1)
        pairs = {tuple(sorted(pair)) for pair in batch["tokens_to_ligand_ligand_bonds:gather_idxs"][valid]}
        assert tuple(sulfur_tokens) in pairs
        cysteine = residue_names.POLYMER_TYPES_WITH_UNKNOWN_AND_GAP.index("CYS")
        active = batch["seq_mask"].astype(bool)
        np.testing.assert_array_equal(batch["aatype"][active], cysteine)
        np.testing.assert_array_equal(batch["msa"][0, active], cysteine)
        np.testing.assert_allclose(batch["profile"][active, cysteine], 1)


@pytest.mark.parametrize("openbind0", [False, True])
def test_unresolved_link_uses_native_ligand_residue_numbering(tmp_path, openbind0):
    protein = atom_array_from_ccd_code("HIS")
    protein = protein[(protein.element != "H") & (protein.atom_name != "OXT")]
    protein.chain_id[:] = "A"
    protein.res_id[:] = 9
    protein.coord[protein.atom_name == "NE2"] = np.nan
    metal = atom_array_from_ccd_code("ZN")
    metal.chain_id[:] = "Z"
    metal.res_id[:] = 45
    atoms = concatenate([protein, metal])
    nitrogen = np.flatnonzero(atoms.atom_name == "NE2")[0]
    zinc = np.flatnonzero(atoms.element == "ZN")[0]
    atoms.bonds.add_bond(nitrogen, zinc, BondType.COORDINATION)
    path = tmp_path / "coordination.cif"
    atom_array_to_file(atoms, path, config=CIFWriteConfig(
        include_entity_categories=True, extra_categories=explicit_bond_categories(atoms)))
    result = annotated_cif_to_input(path, openbind0=openbind0, rng_seeds=(1,))
    assert (("A", 9, "NE2"), ("Z", 1, "ZN")) in result.bonded_atom_pairs
    restored = folding_input.Input.from_json(result.to_json())
    assert (("A", 1, "NE2"), ("Z", 1, "ZN")) in restored.bonded_atom_pairs
    native = result.to_structure(chemical_components.Ccd(user_ccd=result.user_ccd))
    left, right = native.bonds.get_atom_indices(native.atom_key)
    assert len(left) == len(right) == 1


@pytest.mark.parametrize("openbind0", [False, True])
@pytest.mark.parametrize("unresolved", [False, True])
def test_coordination_keeps_requested_platinum_ligands(tmp_path, openbind0, unresolved):
    dna = atom_array_from_ccd_code("DG")
    dna = dna[(dna.element != "H") & (dna.atom_name != "OP3")]
    dna.chain_id[:] = "A"
    dna.res_id[:] = 9
    ligand = atom_array_from_ccd_code("CPT")
    ligand = ligand[ligand.element != "H"]
    ligand.chain_id[:] = "Z"
    ligand.res_id[:] = 49
    if unresolved:
        ligand.coord[ligand.atom_name == "CL2"] = np.nan
    atoms = concatenate([dna, ligand])
    nitrogen = np.flatnonzero(atoms.atom_name == "N7")[0]
    platinum = np.flatnonzero(atoms.atom_name == "PT1")[0]
    atoms.bonds.add_bond(nitrogen, platinum, BondType.COORDINATION)
    path = tmp_path / "platinum.cif"
    atom_array_to_file(atoms, path, config=CIFWriteConfig(
        include_entity_categories=True, extra_categories=explicit_bond_categories(atoms)))
    result = annotated_cif_to_input(path, openbind0=openbind0, rng_seeds=(1,))
    batch = featurise_input(result, chemical_components.Ccd(user_ccd=result.user_ccd), buckets=(64,),
        ref_max_modified_date=datetime.date(2021, 9, 30), fix_standalone_glycans=True,
        of3_weights=openbind0, openbind0=openbind0)[0]
    from alphafold3.model import features
    layout = features._unwrap(batch["token_atoms_layout"])
    selected = (layout.chain_id == "Z") & batch["pred_dense_atom_mask"]
    assert set(layout.atom_name[selected]) == {"PT1", "N1", "N2", "CL1", "CL2"}
    assert result.bonded_atom_types == ("metalc",)
    assert result.covalent_bond_pairs == ()
    restored = folding_input.Input.from_json(result.to_json())
    assert restored.bonded_atom_types == ("metalc",)
    assert restored.bonded_atom_pairs == ((("A", 1, "N7"), ("Z", 1, "PT1")),)


@pytest.mark.parametrize("metal_position", [0, 2, 4])
def test_reference_coordination_preserves_amine_valence_for_any_atom_order(metal_position):
    template = atom_array_from_ccd_code("CPT")
    atoms = template[template.element != "H"]
    metal = int(np.flatnonzero(atoms.atom_name == "PT1")[0])
    for left, right, _ in atoms.bonds.as_array().copy():
        atoms.bonds.add_bond(int(left), int(right), BondType.COORDINATION)
    order = np.insert(np.flatnonzero(atoms.atom_name != "PT1"), metal_position, metal)
    atoms = atoms[order]
    reference = _alias_reference_ccd(atoms, template, {})
    names = reference["chem_comp_atom"]["atom_id"].as_array(str)
    elements = reference["chem_comp_atom"]["type_symbol"].as_array(str)
    np.testing.assert_array_equal(names[elements != "H"], atoms.atom_name)
    charges = reference["chem_comp_atom"]["charge"].as_array(int)
    np.testing.assert_array_equal(charges[elements != "H"], atoms.charge)
    np.testing.assert_array_equal(charges[elements == "H"], 0)
    assert np.count_nonzero(elements == "H") == 6
    bonds = reference["chem_comp_bond"]
    edges = list(zip(bonds["atom_id_1"].as_array(str), bonds["atom_id_2"].as_array(str), strict=True))
    hydrogens = set(names[elements == "H"])
    for nitrogen in ("N1", "N2"):
        assert sum(nitrogen in edge and bool(set(edge) & hydrogens) for edge in edges) == 3
    assert {frozenset(edge) for edge in edges if not set(edge) & hydrogens} == {
        frozenset(("PT1", donor)) for donor in ("N1", "N2", "CL1", "CL2")
    }


@pytest.mark.parametrize("openbind0", [False, True])
@pytest.mark.parametrize("codes", [("ALA", "GLY"), ("DA", "DC"), ("C", "G"), ("NAG",), ("NAG", "NAG"), ("MG",)])
@pytest.mark.parametrize("missing_chain", ["A", "B"])
def test_unobserved_chain_retains_full_native_features(tmp_path, openbind0, codes, missing_chain):
    pieces = []
    for chain, sequence in [("A", ("ALA", "GLY")), ("B", codes)]:
        for index, code in enumerate(sequence):
            atoms = atom_array_from_ccd_code(code)
            atoms = atoms[(atoms.element != "H") & ~np.isin(atoms.atom_name, ["OXT", "OP3", "O3P"])]
            atoms.chain_id[:] = chain
            atoms.res_id[:] = index * 3 + 7
            atoms.ins_code[:] = "A" if index == 0 else "B"
            if code == "MG":
                # Monatomic CCD entries have no ideal geometry; define the fixture's position.
                atoms.coord[:] = 0
            atoms.coord += [index * 5, 20 if chain == "B" else 0, 0]
            pieces.append(atoms)
    atoms = concatenate(pieces)
    expected = None
    for missing in (False, True):
        current = atoms.copy()
        if missing:
            current.coord[current.chain_id == missing_chain] = np.nan
        path = tmp_path / ("missing.cif" if missing else "observed.cif")
        atom_array_to_file(current, path, config=CIFWriteConfig(include_entity_categories=True))
        inp = annotated_cif_to_input(path, name="missing_chain", openbind0=openbind0, rng_seeds=(1,))
        assert {c.id for c in inp.chains} == {"A", "B"}
        batch = featurise_input(inp, chemical_components.Ccd(user_ccd=inp.user_ccd), buckets=(64,),
            ref_max_modified_date=datetime.date(2021, 9, 30), fix_standalone_glycans=True,
            of3_weights=openbind0, openbind0=openbind0)[0]
        numeric = {k: np.asarray(v) for k, v in batch.items()
                   if hasattr(v, "shape") and np.asarray(v).dtype.kind in "biufc"}
        if expected is None:
            expected = numeric
        else:
            assert numeric.keys() == expected.keys()
            for key in numeric:
                np.testing.assert_array_equal(numeric[key], expected[key], err_msg=key)


@pytest.mark.parametrize("openbind0", [False, True])
def test_unrepresentable_chain_rejects_instead_of_returning_partial_input(tmp_path, openbind0):
    from atomworks.enums import ChainType

    pieces = []
    for chain, code, position, kind in [
        ("A", "ALA", 1, ChainType.POLYPEPTIDE_L),
        ("B", "DA", 1, ChainType.DNA_RNA_HYBRID),
        ("B", "C", 2, ChainType.DNA_RNA_HYBRID),
    ]:
        atoms = atom_array_from_ccd_code(code)
        atoms = atoms[(atoms.element != "H") & ~np.isin(atoms.atom_name, ["OXT", "OP3", "O3P"])]
        atoms.chain_id[:] = chain
        atoms.res_id[:] = position
        atoms.set_annotation("chain_type", np.full(len(atoms), int(kind)))
        pieces.append(atoms)
    path = tmp_path / "unsupported_chain.cif"
    atom_array_to_file(concatenate(pieces), path, config=CIFWriteConfig(include_entity_categories=True))
    with pytest.raises(ValueError, match="Unsupported polymer type.*hybrid.*chain B"):
        annotated_cif_to_input(path, openbind0=openbind0, rng_seeds=(1,))


@pytest.mark.parametrize("openbind0", [False, True])
@pytest.mark.parametrize("row_seed", [0, 1])
def test_reference_features_ignore_chemical_bond_row_order(tmp_path, openbind0, row_seed):
    atoms = atom_array_from_ccd_code("HEM")
    atoms = atoms[atoms.element != "H"]
    atoms.chain_id[:] = "A"
    path = tmp_path / "heme.cif"
    atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True))
    expected = None
    for permuted in (False, True):
        if permuted:
            cif = CIFFile.read(path)
            bonds = cif.block["chem_comp_bond"]
            order = np.random.default_rng(row_seed).permutation(bonds.row_count)
            cif.block["chem_comp_bond"] = CIFCategory({key: column.as_array()[order] for key, column in bonds.items()})
            cif.write(path)
        inp = annotated_cif_to_input(path, name="heme_bond_order", openbind0=openbind0, rng_seeds=(1,))
        batch = featurise_input(inp, chemical_components.Ccd(user_ccd=inp.user_ccd), buckets=(64,),
            ref_max_modified_date=datetime.date(2021, 9, 30), fix_standalone_glycans=True,
            of3_weights=openbind0, openbind0=openbind0)[0]
        numeric = {key: np.asarray(value) for key, value in batch.items()
                   if hasattr(value, "shape") and np.asarray(value).dtype.kind in "biufc"}
        if expected is None:
            expected = numeric
        else:
            assert numeric.keys() == expected.keys()
            for key in numeric:
                np.testing.assert_array_equal(numeric[key], expected[key], err_msg=key)


@pytest.mark.parametrize("openbind0", [False, True])
@pytest.mark.parametrize("code,letter", [("DAL", "A"), ("DLE", "L")])
def test_declared_d_peptide_retains_component_and_native_atoms(tmp_path, openbind0, code, letter):
    from atomworks.enums import ChainType
    from alphafold3.model import features

    atoms = atom_array_from_ccd_code(code)
    atoms = atoms[atoms.element != "H"]
    atoms.chain_id[:] = "A"
    atoms.res_id[:] = 1
    atoms.set_annotation("chain_type", np.full(len(atoms), int(ChainType.POLYPEPTIDE_D)))
    path = tmp_path / "d_peptide.cif"
    atom_array_to_file(atoms, path, config=CIFWriteConfig(include_entity_categories=True))
    inp = annotated_cif_to_input(path, openbind0=openbind0, rng_seeds=(1,))
    (chain,) = inp.protein_chains
    assert chain._sequence == letter
    assert list(chain.to_ccd_sequence()) == [code]
    batch = featurise_input(inp, chemical_components.Ccd(user_ccd=inp.user_ccd), buckets=(64,),
        ref_max_modified_date=datetime.date(2021, 9, 30), fix_standalone_glycans=True,
        of3_weights=openbind0, openbind0=openbind0)[0]
    layout = features._unwrap(batch["token_atoms_layout"])
    mask = batch["pred_dense_atom_mask"]
    # Stock OpenBind omits terminal peptide OXT, including modified residues.
    expected = set(atoms.atom_name) - ({"OXT"} if openbind0 else set())
    assert set(layout.atom_name[mask]) == expected
    assert batch["is_protein"][batch["seq_mask"].astype(bool)].all()


@pytest.mark.parametrize("openbind0", [False, True])
@pytest.mark.parametrize("include_op3", [False, True])
@pytest.mark.parametrize("code,kind", [("8OG", "DNA"), ("8OG", "RNA"), ("8OG", "NON_POLYMER"), ("DG", "DNA")])
def test_modified_nucleotide_atom_admission(tmp_path, openbind0, include_op3, code, kind):
    from atomworks.enums import ChainType
    from alphafold3.model import features

    atoms = atom_array_from_ccd_code(code)
    atoms = atoms[(atoms.element != "H") & (include_op3 | (atoms.atom_name != "OP3"))]
    atoms.chain_id[:] = "B"
    atoms.res_id[:] = 1
    atoms.set_annotation("chain_type", np.full(len(atoms), int(ChainType[kind])))
    source, prepared = tmp_path / "nucleotide.cif", tmp_path / "prepared.cif"
    atom_array_to_file(atoms, source, config=CIFWriteConfig(include_entity_categories=True))
    if openbind0 and kind != "NON_POLYMER" and (code == "8OG" or include_op3):
        missing = "OP2" if code == "8OG" else "OP3"
        with pytest.raises(ValueError, match=f"OpenBind cannot retain.*{missing}.*{code}.*chain B"):
            annotated_cif_to_input(source, openbind0=True, prepared_path=prepared)
        assert not prepared.exists()
        return
    inp = annotated_cif_to_input(source, openbind0=openbind0, rng_seeds=(1,), prepared_path=prepared)
    batch = featurise_input(inp, chemical_components.Ccd(user_ccd=inp.user_ccd), buckets=(64,),
        ref_max_modified_date=datetime.date(2021, 9, 30), fix_standalone_glycans=True,
        of3_weights=openbind0, openbind0=openbind0)[0]
    layout = features._unwrap(batch["token_atoms_layout"])
    expected = set(atoms.atom_name)
    if not openbind0 or kind == "NON_POLYMER":
        # These native layouts complete the terminal phosphate from the full CCD.
        expected.add("OP3")
    assert set(layout.atom_name[batch["pred_dense_atom_mask"]]) == expected
    assert prepared.exists()


@pytest.mark.parametrize("openbind0", [False, True])
def test_modified_polymer_retains_nonleaving_oxt(tmp_path, openbind0):
    from alphafold3.model import features

    pieces = []
    for index, code, absent in [(1, "IAS", "OD2"), (2, "ALA", "OXT")]:
        atoms = atom_array_from_ccd_code(code)
        atoms = atoms[(atoms.element != "H") & (atoms.atom_name != absent)]
        atoms.chain_id[:] = "A"
        atoms.res_id[:] = index
        pieces.append(atoms)
    atoms = concatenate(pieces)
    left = np.flatnonzero((atoms.res_id == 1) & (atoms.atom_name == "CG")).item()
    right = np.flatnonzero((atoms.res_id == 2) & (atoms.atom_name == "N")).item()
    atoms.bonds.add_bond(left, right, BondType.SINGLE)
    source = tmp_path / "isopeptide.cif"
    atom_array_to_file(atoms, source, config=CIFWriteConfig(
        include_entity_categories=True, extra_categories=explicit_bond_categories(atoms)))
    inp = annotated_cif_to_input(source, openbind0=openbind0, rng_seeds=(1,))
    batch = featurise_input(inp, chemical_components.Ccd(user_ccd=inp.user_ccd), buckets=(64,),
        ref_max_modified_date=datetime.date(2021, 9, 30), fix_standalone_glycans=True,
        of3_weights=openbind0, openbind0=openbind0)[0]
    layout = features._unwrap(batch["token_atoms_layout"])
    names = set(layout.atom_name[batch["pred_dense_atom_mask"] & (layout.res_id == 1)])
    assert names == set(pieces[0].atom_name)
    if openbind0:
        tokens = [np.flatnonzero(np.any((layout.res_id == position) & (layout.atom_name == name)
                                       & batch["pred_dense_atom_mask"], axis=1)).item()
                  for position, name in [(1, "CG"), (2, "N")]]
        valid = batch["tokens_to_ligand_ligand_bonds:gather_mask"].all(axis=1)
        pairs = batch["tokens_to_ligand_ligand_bonds:gather_idxs"][valid]
        assert frozenset(tokens) in {frozenset(pair) for pair in pairs}


@pytest.mark.parametrize("openbind0", [False, True])
def test_fixed_selenomethionine_keeps_selenium(tmp_path, openbind0):
    parts = []
    for index, code in enumerate(("ALA", "MSE", "ALA"), 1):
        part = residue(code)
        part = part[(part.element != "H") & (part.atom_name != "OXT")]
        part.chain_id[:] = "A"
        part.res_id[:] = index
        parts.append(part)
    atoms = concatenate(parts)
    atoms.set_annotation("occupancy", np.ones(len(atoms)))
    atoms.set_annotation("b_factor", np.zeros(len(atoms)))
    path = tmp_path / "mse.cif"
    atom_array_to_file(
        atoms, path, config=CIFWriteConfig(include_entity_categories=True)
    )
    fixed = annotated_cif_to_input(path, rng_seeds=(1,), openbind0=openbind0)
    assert fixed.protein_chains[0].ptms == (("MSE", 2),)
    ccd = chemical_components.Ccd(user_ccd=fixed.user_ccd)
    from alphafold3.model import features

    batch = featurise_input(
        fixed, ccd, buckets=(32,),
        ref_max_modified_date=datetime.date(2021, 9, 30),
        fix_standalone_glycans=True, of3_weights=openbind0, openbind0=openbind0,
    )[0]
    layout = features._unwrap(batch["token_atoms_layout"])
    selenium = (layout.atom_name == "SE") & batch["pred_dense_atom_mask"]
    assert selenium.sum() == 1
    # Preserved selenium needs atom tokens; the default reader still normalizes MSE.
    mse_atoms = (layout.res_name == "MSE") & batch["pred_dense_atom_mask"]
    assert np.count_nonzero(mse_atoms.any(axis=1)) == 8
    assert int(batch["seq_mask"].sum()) == 10
    np.testing.assert_array_equal(batch["ref_element"][selenium], [34])
    assert not ((layout.atom_name == "SD") & batch["pred_dense_atom_mask"]).any()
    default = folding_input.Input.from_mmcif(path.read_text(), ccd=ccd)
    assert default.protein_chains[0].ptms == ()
